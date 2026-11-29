"""Y34-S1 / Y34-S2: one experiment loop in the console (ADR-0077, design 17 section 8.4).

The loops read here are run by the REAL experiment controller (`ExperimentLoop` with the deterministic
proposer and, for the search, a real Optuna study) on the anomaly fixture project; only the trial runner is a
stand-in that writes dev predictions whose quality the proposed parameter decides. So the events the console
folds are the events the factory writes: a refused proposal of every kind used here, an adopted and a kept
trial, a failed one, a loop paused by the kill switch and resumed, a search.

S1: per proposal, what became of it, its dev values (the recorded ones) and the stop reason, compared with the
ledger's own events and with the owner's `store.fold`; the hypothesis is free text holding canaries (an SMS, a
card number, an address, a secret word) and none reaches an answer, an error or a log; a value is shown only
inside the owner's bounds; one bad event refuses only what rests on it; the ledger is opened read-only, only
through regular files, and unreadable is 503, never "no such loop".

S2: the search of the loop under the Search screen's rules (the trial values the study's records hold,
optimistic, no trend from fewer than two points: the screen's Vitest tests, run here and asserted by name).

Fixture numbers are structure checks, never performance evidence.
"""

# ruff: noqa: E501  (quoted SQL and test titles)

from __future__ import annotations

import ast
import hashlib
import json
import logging
import os
import re
import shutil
import sqlite3
import subprocess
import sys
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, get_args

import numpy as np
import pandas as pd
import psutil
import pytest
import yaml
from fastapi.testclient import TestClient
from filelock import FileLock

from mlops_factory.cases import case_module
from mlops_factory.console.app import create_app
from mlops_factory.console.readmodels import loop_detail, search, vocab
from mlops_factory.console.readmodels import loop_detail_models as lm
from mlops_factory.console.readmodels import wf_models as wm
from mlops_factory.console.readmodels.dashboard import ReadModels, StoreUnreadable
from mlops_factory.console.readmodels.evaluations_models import METRIC_NAMES
from mlops_factory.console.webcheck import offline_env
from mlops_factory.contracts.base import CASES
from mlops_factory.control.budget import STOP_FLAG, Budget
from mlops_factory.control.ledger import Ledger
from mlops_factory.loops.experiment import scope, store, workspace
from mlops_factory.loops.experiment.controller import ExperimentConfig, ExperimentLoop
from mlops_factory.loops.experiment.hypothesis import SCHEMA, Verdict
from mlops_factory.loops.experiment.proposers import ClaudeProposer, DeterministicProposer
from mlops_factory.paths import FactoryPaths
from mlops_factory.testing import anomaly as ta

ROOT = Path(__file__).resolve().parents[2]
CONSOLE = ROOT / "console"
SRC_PY = ROOT / "src" / "mlops_factory"
PORT = 8342
BASE = f"http://127.0.0.1:{PORT}"
PARAM = "train.iforest.n_estimators"
FAILS, INTERRUPTS = 999, 998  # parameter values on which the stand-in trial fails / is interrupted once

# raw-looking values planted wherever a person or an agent writes free text or a free name
CARD = "4111111111111111"
CANARIES = (
    "CANARYY34 WIN a free prize, call 0800 123 456",
    "CANARYY34-4111 1111 1111 1111",
    "canaryy34.person@example.com",
    "CANARYY34 the holder is Jane Roe, born 1990-01-02",
)
SHORT = ("CANARYY34", "canaryy34", CARD, "4111 1111", "free prize", "Jane Roe")


def leaked(text: str) -> list[str]:
    return [s for s in SHORT if s in text]


def sha_marker(text: str) -> str:
    return "text-sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


# ----------------------------------------------------------------------------- the real loops


def hypothesis(
    params: dict[str, Any] | None = None, *, ranges: dict[str, Any] | None = None, **over: Any
) -> dict[str, Any]:
    h: dict[str, Any] = {
        "schema_version": SCHEMA,
        "case": "anomaly",
        "model": "iforest",
        "observation": CANARIES[0],
        "change": CANARIES[1],
        "mechanism": CANARIES[2],
        "scope": {"params": params or {}, "ranges": ranges or {}, "paths": []},
        "expected": {"metric": "average_precision", "direction": "increase", "min_effect": 0.001},
        "refute_if": CANARIES[3],
    }
    h.update(over)
    return h


def stand_in_runner(root: Path) -> Any:
    """Writes dev predictions of the quality the proposed parameter decides; fails or is interrupted on the two
    special values (the interruption sets the kill switch, once)."""
    dev = pd.read_parquet(FactoryPaths(root).data / "splits" / "anomaly" / "dev.parquet")
    y = dev["Machine failure"].to_numpy(float)
    interrupted: list[bool] = []

    def runner(ws: Path, case: str, **kw: Any) -> workspace.TrialRun:
        kw["on_start"](os.getpid(), psutil.Process().create_time())
        params = yaml.safe_load((ws / "pipelines" / case / "params.yaml").read_text(encoding="utf-8"))
        n = params["train"]["iforest"]["n_estimators"]
        if n == FAILS:
            return workspace.TrialRun(1, 0.2, 0.2, failure_class="implementation_bug")
        if n == INTERRUPTS and not interrupted:
            interrupted.append(True)
            with Ledger(FactoryPaths(root).control_db) as led:
                Budget(led).set_flag(STOP_FLAG, "1", actor="t", reason=CANARIES[0])
            return workspace.TrialRun(None, 0.2, 0.2, interrupted=True)
        score = y * (n / 100.0) + np.random.default_rng(7).normal(size=len(y))
        w = FactoryPaths(ws).work / case
        (w / "predictions" / "iforest").mkdir(parents=True, exist_ok=True)
        (w / "model" / "iforest").mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"row_id": dev["row_id"].astype(str), "score": score}).to_parquet(
            w / "predictions" / "iforest" / "dev.parquet"
        )
        (w / "model" / "iforest" / "train.json").write_text(
            json.dumps({"mlflow_run_id": "fake", "trial_key": "k"})
        )
        kw["log"].parent.mkdir(parents=True, exist_ok=True)
        kw["log"].write_text(CANARIES[0])
        return workspace.TrialRun(0, 0.2, 0.2, ran=["train"])

    return runner


PLAIN = "exploop-req-plain-1"
SEARCH = "exploop-req-search-1"
PAUSE = "exploop-req-pause-1"


@dataclass
class World:
    root: Path
    paused: dict[str, Any]  # the console's answer for the paused loop, taken while it was paused

    @property
    def paths(self) -> FactoryPaths:
        return FactoryPaths(self.root)


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> World:
    root = ta.make_project(tmp_path_factory.mktemp("y34"), n=4000)
    (root / "contracts" / "policy").mkdir(parents=True, exist_ok=True)
    for name in ("budgets.yaml", "operations.yaml"):
        shutil.copy(ROOT / "contracts" / "policy" / name, root / "contracts" / "policy" / name)
    runner = stand_in_runner(root)

    def run(request: str, items: list[dict[str, Any]], **kw: Any) -> dict[str, Any]:
        cfg = ExperimentConfig(case="anomaly", request=request, profile="standard", **kw)
        return ExperimentLoop(root, cfg, DeterministicProposer(items), runner=runner).run()

    bad_scope = hypothesis(
        {"train.alert_rate_cap": 0.5, f"train.{CARD}.x": CANARIES[0]},
        model=f"m{CARD}",
    )
    bad_scope["scope"]["paths"] = [f"contracts/{CANARIES[3]}"]
    out_of_range = hypothesis({PARAM: int(CARD)})
    out_of_range["expected"] = {
        "metric": f"canaryy34_{CARD}",
        "direction": "increase",
        "min_effect": 4111111111111111.0,
    }
    items = [
        bad_scope,
        out_of_range,
        hypothesis({PARAM: 600}, assessment={"trial": 99, "verdict": "improved", "note": CANARIES[0]}),
        hypothesis({PARAM: 20}),
        hypothesis({PARAM: 20}),
        {"schema_version": SCHEMA, "case": "anomaly", "observation": CANARIES[1], "change": 7},
        {"action": "stop", "reason": CANARIES[0]},
    ]
    out = run("req-plain", items)
    assert (out["state"], out["final"]["reason"]) == ("frozen", "proposer_done"), out
    out = run(
        "req-search",
        [hypothesis(ranges={PARAM: {"low": 20, "high": 800}}), {"action": "stop", "reason": CANARIES[3]}],
        tuning=True,
        trials_per_range=3,
    )
    assert out["loop"] == SEARCH and out["final"]["reason"] == "proposer_done", out
    pause_items = [
        hypothesis({PARAM: FAILS}),
        hypothesis({PARAM: INTERRUPTS}),
        {"action": "stop", "reason": "done"},
    ]
    out = run("req-pause", pause_items)
    assert out["state"] == "stopped", out
    paused = loop_detail.loop_detail(ReadModels(FactoryPaths(root)), PAUSE)
    assert paused is not None
    with Ledger(FactoryPaths(root).control_db) as led:
        Budget(led).set_flag(STOP_FLAG, "0", actor="t", reason="clear")
    out = run("req-pause", pause_items)
    assert out["final"]["reason"] == "proposer_done", out
    return World(root, paused.model_dump(mode="json"))


@pytest.fixture
def copy(world: World, tmp_path: Path) -> World:
    """A private copy of the project, to damage."""
    dst = tmp_path / "proj"
    shutil.copytree(world.root, dst, symlinks=True)
    return World(dst, world.paused)


@pytest.fixture
def client_of() -> Iterator[Callable[[Path], TestClient]]:
    opened: list[tuple[Any, TestClient]] = []

    def make(root: Path) -> TestClient:
        app = create_app(root, port=PORT, default_static=False)
        client = TestClient(app, base_url=BASE, raise_server_exceptions=False)
        client.__enter__()
        opened.append((app, client))
        return client

    yield make
    for app, client in opened:
        client.__exit__(None, None, None)
        app.state.console.close()


def answer(w: World, loop: str) -> dict[str, Any]:
    found = loop_detail.loop_detail(ReadModels(w.paths), loop)
    assert found is not None
    return found.model_dump(mode="json")


def events(w: World, loop: str) -> list[dict[str, Any]]:
    """The loop's events, read here with plain SQL (not with the code under test)."""
    conn = sqlite3.connect(w.paths.control_db)
    try:
        rows = conn.execute(
            "SELECT seq, kind, detail_json FROM events WHERE entity='experiment_loop' AND entity_id=? ORDER BY seq",
            (loop,),
        ).fetchall()
    finally:
        conn.close()
    return [{"seq": s, "kind": k, "detail": json.loads(d)} for s, k, d in rows]


def of(w: World, loop: str, kind: str) -> list[dict[str, Any]]:
    return [e["detail"] for e in events(w, loop) if e["kind"] == kind]


def damage(w: World, sql: str, args: tuple[Any, ...] = ()) -> None:
    """Edits the ledger as something that is not the factory would (the append-only triggers dropped)."""
    conn = sqlite3.connect(w.paths.control_db)
    try:
        conn.execute("DROP TRIGGER IF EXISTS events_no_update")
        conn.execute("DROP TRIGGER IF EXISTS events_no_delete")
        assert conn.execute(sql, args).rowcount != 0, sql
        conn.commit()
    finally:
        conn.close()


def seq_of(w: World, loop: str, kind: str, index: int = 0) -> int:
    return int([e["seq"] for e in events(w, loop) if e["kind"] == kind][index])


def set_detail(w: World, seq: int, value: Any) -> None:
    damage(w, "UPDATE events SET detail_json=? WHERE seq=?", (value, seq))


def progress(doc: dict[str, Any]) -> list[str]:
    return [i["progress"] for i in doc["iterations"]]


def number(measure: dict[str, Any]) -> Any:
    assert measure["state"] == "measured", measure
    return measure["value"]


# ----------------------------------------------------------------------------- S1: what the loop did


def test_s1_each_proposal_says_what_became_of_it_and_why_the_loop_stopped(world: World) -> None:
    doc = answer(world, PLAIN)
    assert progress(doc) == ["refused", "refused", "adopted", "kept", "refused", "refused", "proposer_stop"]
    codes = [set(i["refusal_codes"]) for i in doc["iterations"]]
    assert {"not_tunable", "protected_path", "unknown_model"} <= codes[0]
    assert {"wrong_metric", "out_of_range"} <= codes[1]
    assert (
        codes[4] == {"already_tested"} and codes[5] == {"not_falsifiable"} and codes[2] == codes[3] == set()
    )
    assert [i["loop_trial"] for i in doc["iterations"]] == [None, None, 1, 2, None, None, None]
    assert [i["verdict"] for i in doc["iterations"]] == [None, None, "supported", "refuted", None, None, None]
    assert [i["claim_differs"] for i in doc["iterations"]] == [False, False, True, False, False, False, False]
    assert [i["proposer"] for i in doc["iterations"]] == ["deterministic"] * 7
    assert (doc["stop_state"], doc["summary"]["stop_reason"], doc["summary"]["status"]) == (
        "recorded",
        "proposer_done",
        "frozen",
    )
    assert (doc["outcome"], doc["best_trial"], doc["summary"]["incumbent_trial"]) == (
        "candidate_frozen",
        1,
        1,
    )
    assert (doc["case"], doc["model_name"], doc["primary_metric"], doc["metric_direction"]) == (
        "anomaly",
        "iforest",
        "average_precision",
        "maximize",
    )
    assert number(doc["iteration_count"]) == 7 and doc["iterations_not_listed"] == 0
    assert number(doc["summary"]["trials"]) == 2 and number(doc["summary"]["stagnation"]) == 1
    assert doc["summary"]["fixes"]["state"] == "not_measured" and doc["summary"]["fixes"]["value"] is None
    assert number(doc["unreadable_events"]) == 0 and not doc["events_truncated"]
    assert doc["search_state"] == "not_a_search" and doc["search"] is None
    assert "optimistic" in doc["optimism_notice"]


def test_s1_the_dev_values_are_the_recorded_ones_and_a_proposal_without_a_trial_has_none(
    world: World,
) -> None:
    doc = answer(world, PLAIN)
    decisions = {d["trial"]: d for d in of(world, PLAIN, "decision")}
    for item in doc["iterations"]:
        names = (
            "dev_value",
            "dev_lower",
            "dev_upper",
            "incumbent_value",
            "delta",
            "delta_lower",
            "delta_upper",
            "threshold",
        )
        if item["loop_trial"] is None:
            for name in names:  # never a 0 for a value nobody measured
                assert (item[name]["state"], item[name]["value"], item[name]["reason"]) == (
                    "not_measured",
                    None,
                    "not_applicable",
                )
            continue
        d = decisions[item["loop_trial"]]
        want = (
            d["metric"]["value"],
            d["metric"]["low"],
            d["metric"]["high"],
            d["incumbent_metric"]["value"],
            d["delta"]["value"],
            d["delta"]["low"],
            d["delta"]["high"],
            d["threshold"],
        )
        assert tuple(number(item[name]) for name in names) == want
        assert item["incumbent_trial"] == d["incumbent_trial"]
        assert "optimistic" in item["dev_value"]["note"]
    (observed,) = of(world, PLAIN, "observed")
    start = doc["start"]
    assert start["availability"] == "recorded"
    assert number(start["dev_value"]) == observed["metric"]["value"]
    assert number(start["row_count"]) == observed["metric"]["rows"] > 0


@pytest.mark.parametrize("loop", [PLAIN, SEARCH, PAUSE])
def test_s1_the_console_folds_the_events_as_the_loops_own_store_does(world: World, loop: str) -> None:
    with Ledger(world.paths.control_db) as led:
        owner = store.fold(led, loop)
    with loop_detail.open_ledger(world.paths) as conn:
        mine = loop_detail.fold(loop, loop_detail._read(conn, loop))
    assert mine is not None and mine.bad_count == 0
    view = mine.view
    assert (view.state, view.reason, view.stagnation, view.resumes, view.trial_count) == (
        owner.state,
        owner.reason,
        owner.stagnation,
        owner.resumes,
        owner.trial_count,
    )
    assert mine.proposals == owner.proposals
    assert sorted(mine.refused) == sorted(r["proposal"] for r in owner.refusals)
    assert set(view.trials) == set(owner.trials)
    for n, t in owner.trials.items():
        got = view.trials[n]
        assert (got.proposal, got.attempt, got.failed, (got.decision or {}).get("outcome")) == (
            t.proposal,
            t.attempt,
            t.failed,
            (t.decision or {}).get("outcome"),
        )
    assert view.tuned == owner.tuned
    assert {k: (v["points"], v["closed"]) for k, v in view.ranges.items()} == {
        k: (v["points"], v["closed"]) for k, v in owner.ranges.items()
    }
    assert (view.incumbent or {}).get("trial") == (owner.incumbent or {}).get("trial")


def test_s1_a_paused_loop_a_failed_trial_and_a_resume(world: World) -> None:
    paused = world.paused
    assert (paused["summary"]["status"], paused["stop_state"], paused["summary"]["stop_reason"]) == (
        "stopped",
        "recorded",
        "kill_switch",
    )
    assert progress(paused) == ["failed", "open"]
    failed, open_ = paused["iterations"]
    assert failed["failure_class"] == "implementation_bug" and failed["verdict"] is None
    assert open_["dev_value"]["state"] == "not_measured" and open_["dev_value"]["reason"] == "not_recorded"
    after = answer(world, PAUSE)
    assert progress(after)[0] == "failed" and progress(after)[1] in ("adopted", "kept")
    assert number(after["summary"]["resumes"]) == 1
    assert number(after["iterations"][1]["attempt_count"]) == 2


def test_s1_a_hypothesis_is_markers_and_lengths_and_only_values_inside_the_owners_bounds(
    world: World,
) -> None:
    doc = answer(world, PLAIN)
    first = doc["iterations"][0]
    sentences = {s["part"]: s for s in first["sentences"]}
    for part, text in zip(("observation", "change", "mechanism", "refute_if"), CANARIES, strict=True):
        assert sentences[part] == {
            "part": part,
            "availability": "marked",
            "text_digest": sha_marker(text),
            "text_length": len(text),
        }
    h = first["hypothesis"]
    assert h["model_name"] == sha_marker(f"m{CARD}") and h["scope_paths"] == 1
    assert {(p["path"], p["setting"], p["withheld"]) for p in h["params"]} == {
        (sha_marker("train.alert_rate_cap"), None, "not_tunable"),
        (sha_marker(f"train.{CARD}.x"), None, "not_tunable"),
    }
    second = doc["iterations"][1]["hypothesis"]
    assert second["expected_metric"] == sha_marker(f"canaryy34_{CARD}")
    assert [(p["path"], p["setting"], p["withheld"]) for p in second["params"]] == [
        (PARAM, None, "outside_range")
    ]
    assert second["min_effect"]["state"] == "refused" and second["min_effect"]["value"] is None
    third = doc["iterations"][2]["hypothesis"]
    assert [(p["path"], p["setting"], p["withheld"]) for p in third["params"]] == [(PARAM, 600, None)]
    assert number(third["min_effect"]) == 0.001 and third["expected_direction"] == "increase"
    partial = doc["iterations"][5]
    got = {s["part"]: (s["availability"], s["text_digest"]) for s in partial["sentences"]}
    assert got["observation"] == ("marked", sha_marker(CANARIES[1]))
    assert got["change"] == ("unreadable", None) and got["mechanism"] == ("not_recorded", None)
    stop = doc["iterations"][6]
    assert stop["hypothesis"] is None
    assert stop["sentences"] == [
        {
            "part": "proposer_note",
            "availability": "marked",
            "text_digest": sha_marker(CANARIES[0]),
            "text_length": len(CANARIES[0]),
        }
    ]


def test_s1_no_canary_reaches_an_answer_an_error_or_a_log(
    world: World,
    client_of: Callable[[Path], TestClient],
    caplog: pytest.LogCaptureFixture,
    capfd: pytest.CaptureFixture[str],
) -> None:
    raw = json.dumps([e["detail"] for loop in (PLAIN, SEARCH, PAUSE) for e in events(world, loop)])
    for planted in ("CANARYY34 WIN", CARD, "canaryy34.person", "Jane Roe"):
        assert planted in raw, f"the ledger lost the canary {planted}: the check would be vacuous"
    caplog.set_level(logging.DEBUG)
    client = client_of(world.root)
    urls = [f"/api/development/{loop}" for loop in (PLAIN, SEARCH, PAUSE)]
    urls += [
        "/api/development",
        "/api/tuning",
        "/api/experiments/req-plain",
        "/api/experiments/req-search",
        "/api/experiments/req-pause",
    ]
    for url in urls:
        got = client.get(url)
        assert got.status_code == 200, (url, got.text[:200])
        assert leaked(got.text) == [], url
    for url in (
        f"/api/development/exploop-{CARD}-x",
        "/api/development/exploop-canaryy34-9",
        f"/api/development/{PLAIN}?q={CARD}",
    ):
        got = client.get(url)
        assert got.status_code in (404, 422) and leaked(got.text) == [], (
            url,
            got.status_code,
            got.text[:200],
        )
    out = capfd.readouterr()
    logged = "\n".join(r.getMessage() for r in caplog.records if not r.name.startswith("httpx"))
    assert leaked(logged) == [] and leaked(out.out + out.err) == []


def test_s1_the_list_links_to_exactly_the_loops_the_detail_answers(
    world: World, client_of: Callable[[Path], TestClient]
) -> None:
    client = client_of(world.root)
    listed = client.get("/api/development").json()["items"]
    assert {i["loop_id"] for i in listed} == {PLAIN, SEARCH, PAUSE}
    for item in listed:
        detail = client.get(f"/api/development/{item['loop_id']}").json()
        for key in ("status", "stop_reason", "case", "incumbent_trial", "searched"):
            assert detail["summary"][key] == item[key], (item["loop_id"], key)
        for key in ("trials", "hypotheses", "attempts", "stagnation", "resumes", "fixes"):
            assert (detail["summary"][key]["state"], detail["summary"][key]["value"]) == (
                item[key]["state"],
                item[key]["value"],
            ), key


# ----------------------------------------------------------------------------- S1: one bad event, one refusal


def test_s1_an_unreadable_decision_refuses_what_rests_on_it_and_nothing_else(copy: World) -> None:
    before = answer(copy, PLAIN)
    set_detail(copy, seq_of(copy, PLAIN, "decision", 1), "not json " + CANARIES[0])
    doc = answer(copy, PLAIN)
    assert progress(doc) == [
        "refused",
        "refused",
        "adopted",
        "unknown",
        "refused",
        "refused",
        "proposer_stop",
    ]
    assert doc["iterations"][3]["dev_value"]["state"] == "not_measured"
    assert doc["iterations"][3]["dev_value"]["reason"] == "unavailable"
    assert doc["iterations"][2]["dev_value"] == before["iterations"][2]["dev_value"]
    assert number(doc["unreadable_events"]) == 1
    assert (
        doc["summary"]["stagnation"]["state"] == "refused" and doc["summary"]["stagnation"]["value"] is None
    )
    assert doc["summary"]["incumbent_trial"] is None
    assert number(doc["summary"]["trials"]) == 2 and number(doc["iteration_count"]) == 7
    assert doc["summary"]["stop_reason"] == "proposer_done"
    assert leaked(json.dumps(doc)) == []


@pytest.mark.parametrize(
    "bad", ["NaN", "Infinity", "1e400", '"' + CARD + '"', "123456789012345678901", "true"]
)
def test_s1_a_decision_value_that_is_no_value_is_refused_alone(copy: World, bad: str) -> None:
    seq = seq_of(copy, PLAIN, "decision", 1)
    detail = of(copy, PLAIN, "decision")[1]
    detail["metric"]["value"] = "@@"
    set_detail(copy, seq, json.dumps(detail).replace('"@@"', bad))
    item = answer(copy, PLAIN)["iterations"][3]
    assert (item["progress"], item["dev_value"]["state"], item["dev_value"]["value"]) == (
        "kept",
        "refused",
        None,
    )
    assert item["delta"]["state"] == "measured" and item["dev_lower"]["state"] == "measured"


@pytest.mark.parametrize(
    "stored",
    [
        pytest.param("{" + '"x": "' + "a" * (loop_detail.MAX_DETAIL_BYTES + 10) + '"}', id="too_long"),
        pytest.param(b"\xff\xfe\x00bad", id="not_utf8_blob"),
        pytest.param("[1, 2]", id="not_an_object"),
        pytest.param("[" * 100_000, id="nested_too_deep"),
    ],
)
def test_s1_a_proposal_that_cannot_be_read_is_refused_alone(copy: World, stored: Any) -> None:
    set_detail(copy, seq_of(copy, PLAIN, "proposal", 2), stored)
    doc = answer(copy, PLAIN)
    item = doc["iterations"][2]
    assert (item["integrity"], item["hypothesis"], item["sentences"], item["proposer"]) == (
        "unreadable",
        None,
        [],
        None,
    )
    assert item["progress"] == "adopted"  # what the ledger recorded about it still stands
    assert [i["integrity"] for i in doc["iterations"]].count("unreadable") == 1
    assert number(doc["iteration_count"]) == 7 and number(doc["unreadable_events"]) == 1


def test_s1_a_text_column_that_is_not_utf8_does_not_fail_the_page(copy: World) -> None:
    damage(
        copy, "UPDATE events SET ts=CAST(X'FFFE41' AS TEXT) WHERE seq=?", (seq_of(copy, PLAIN, "created"),)
    )
    doc = answer(copy, PLAIN)
    assert doc["time_refused"] is True and doc["summary"]["created_at"] is None
    assert progress(doc)[2] == "adopted" and number(doc["unreadable_events"]) == 0


def test_s1_an_event_of_unknown_kind_makes_later_numbers_untrusted_and_counts_refused(copy: World) -> None:
    damage(
        copy, "UPDATE events SET kind=CAST(X'FF' AS TEXT) WHERE seq=?", (seq_of(copy, PLAIN, "proposal", 4),)
    )
    doc = answer(copy, PLAIN)
    assert [i["integrity"] for i in doc["iterations"]] == ["ok"] * 4 + ["unreadable"] * 2
    assert progress(doc)[:4] == ["refused", "refused", "adopted", "kept"]
    assert progress(doc)[4:] == ["unknown", "unknown"]
    for name in ("trials", "attempts", "stagnation", "resumes", "hypotheses"):
        assert doc["summary"][name]["state"] == "refused", name
    assert doc["iteration_count"]["state"] == "refused"


def test_s1_hypothesis_parts_of_the_wrong_type_are_said_and_the_rest_shown(copy: World) -> None:
    seq = seq_of(copy, PLAIN, "proposal", 2)
    detail = of(copy, PLAIN, "proposal")[2]
    detail["hypothesis"].update(
        observation=[CARD],
        scope={"params": [CARD], "paths": CARD},
        expected={"metric": [CARD], "direction": CARD, "min_effect": CARD},
    )
    detail["source"] = CANARIES[0]
    set_detail(copy, seq, json.dumps(detail))
    doc = answer(copy, PLAIN)
    item = doc["iterations"][2]
    h = item["hypothesis"]
    assert (
        h["availability"],
        h["params"],
        h["scope_paths"],
        h["expected_metric"],
        h["expected_direction"],
    ) == ("unreadable", [], None, None, None)
    assert h["min_effect"]["state"] == "refused" and item["proposer"] == "other"
    assert item["sentences"][0] == {
        "part": "observation",
        "availability": "unreadable",
        "text_digest": None,
        "text_length": None,
    }
    assert item["sentences"][1]["availability"] == "marked"
    assert leaked(json.dumps(doc)) == []


@pytest.mark.parametrize(
    ("spec", "withheld"),
    [
        ({"low": 20, "high": 800}, None),
        ({"low": 1, "high": 800}, "outside_range"),
        ({"low": 20, "high": int(CARD)}, "outside_range"),
        ({"low": CARD}, "wrong_type"),
        ({"choices": [CARD]}, "wrong_type"),
        (CARD, "unreadable"),
    ],
)
def test_s1_a_range_is_shown_only_whole_and_inside_the_owners_bounds(spec: Any, withheld: str | None) -> None:
    item = loop_detail._range(scope.tunables("anomaly"), PARAM, spec, True)
    assert item.withheld == withheld
    if withheld is not None:
        assert (item.low, item.high, item.choices) == (None, None, [])


@pytest.mark.parametrize("case", CASES)
def test_s1_every_tunable_value_inside_its_bounds_is_shown_and_none_outside(case: str) -> None:
    table = scope.tunables(case)
    for path, t in table.items():
        if t.kind == "choice":
            for c in t.choices:
                assert loop_detail.judge(table, path, c, admitted=False) == (c, None)
            assert loop_detail.judge(table, path, CARD, admitted=False)[1] == "outside_range"
        else:
            assert t.low is not None and t.high is not None
            low = int(t.low) if t.kind == "int" else t.low
            assert loop_detail.judge(table, path, low, admitted=False) == (low, None)
            assert loop_detail.judge(table, path, int(t.high) + 1, admitted=False)[0] is None
            assert loop_detail.judge(table, path, "x", admitted=False)[1] == "wrong_type"
    assert loop_detail.judge(table, "train.seed", 42, admitted=True) == (42, None)
    assert loop_detail.judge(table, "train.seed", 42, admitted=False)[1] == "seed_not_admitted"
    assert loop_detail.judge(table, "train.seed", int(CARD), admitted=True)[1] == "seed_not_admitted"
    assert loop_detail.judge(table, "train.alert_rate_cap", 0.5, admitted=True) == (None, "not_tunable")


def test_s1_a_first_event_that_cannot_be_read_keeps_the_page_and_withholds_the_values(copy: World) -> None:
    set_detail(copy, seq_of(copy, PLAIN, "created"), "not json")
    doc = answer(copy, PLAIN)
    assert (doc["integrity"], doc["case"], doc["model_name"], doc["search_state"]) == (
        "unreadable",
        None,
        None,
        "unknown",
    )
    assert progress(doc)[2] == "adopted"
    assert [(p["setting"], p["withheld"]) for p in doc["iterations"][2]["hypothesis"]["params"]] == [
        (None, "case_unknown")
    ]


@pytest.mark.parametrize(
    ("ts", "refused", "shown"),
    [
        ("0001-01-01T00:00:00+00:00", True, None),
        ("9999-12-31T23:59:59-12:00", True, None),
        (CARD, True, None),
        ("2026-11-15T00:00:00", False, "2026-11-15T00:00:00Z"),  # no zone: read as UTC
    ],
)
def test_s1_an_extreme_or_naive_time_refuses_only_that_time(
    copy: World, ts: str, refused: bool, shown: str | None
) -> None:
    damage(copy, "UPDATE events SET ts=? WHERE seq=?", (ts, seq_of(copy, PLAIN, "created")))
    doc = answer(copy, PLAIN)
    assert (doc["time_refused"], doc["summary"]["created_at"]) == (refused, shown)
    assert doc["summary"]["updated_at"] is not None and leaked(json.dumps(doc)) == []


@pytest.mark.parametrize("column", ["to_state", "detail_json"])
def test_s1_a_last_transition_that_cannot_be_read_is_not_called_running_or_not_stopped(
    copy: World, column: str
) -> None:
    last = seq_of(copy, PLAIN, "transition", -1)
    damage(
        copy, f"UPDATE events SET {column}=? WHERE seq=?", ("x" * 300 if column == "to_state" else "{", last)
    )
    doc = answer(copy, PLAIN)
    assert doc["stop_state"] == "unreadable" and doc["summary"]["stop_reason"] is None
    if column == "to_state":
        assert doc["summary"]["status"] == "unreadable" and doc["outcome"] is None
    else:
        assert doc["summary"]["status"] == "frozen"


def test_s1_a_cut_loop_says_so_and_measures_nothing_it_did_not_read(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    kinds = [e["kind"] for e in events(world, PLAIN)]
    cut = (
        kinds.index("trial_admitted", kinds.index("trial_admitted") + 1) + 1
    )  # up to the first trial of a hypothesis
    monkeypatch.setattr(loop_detail, "MAX_EVENTS", cut)
    doc = answer(world, PLAIN)
    assert doc["events_truncated"] is True
    assert (doc["summary"]["status"], doc["summary"]["stop_reason"]) == (
        "frozen",
        "proposer_done",
    )  # read apart
    for measure in (
        doc["iteration_count"],
        doc["unreadable_events"],
        doc["summary"]["trials"],
        doc["summary"]["stagnation"],
    ):
        assert (measure["state"], measure["value"]) == ("not_measured", None)
    assert progress(doc) == ["refused", "refused", "unknown"]
    monkeypatch.setattr(loop_detail, "MAX_EVENTS", len(kinds))
    assert answer(world, PLAIN)["events_truncated"] is False


def test_s1_a_loop_whose_details_exceed_the_total_bound_is_cut_and_says_so(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(loop_detail, "MAX_TOTAL_BYTES", 6000)
    doc = answer(world, PLAIN)
    assert doc["events_truncated"] is True and doc["iteration_count"]["value"] is None
    assert len(doc["iterations"]) < 7


@pytest.mark.parametrize(
    ("kind", "loop", "unknown"),
    [
        ("claim_refused", PLAIN, "claim_differs"),
        ("range_closed", SEARCH, "range_closed"),
        ("proposal", SEARCH, "range_points"),
    ],
)
def test_s1_what_an_unreadable_event_may_hold_is_unknown_never_false_or_zero(
    copy: World, kind: str, loop: str, unknown: str
) -> None:
    set_detail(copy, seq_of(copy, loop, kind, 1 if kind == "proposal" else 0), "{")
    items = answer(copy, loop)["iterations"]
    if unknown == "claim_differs":
        assert [i["claim_differs"] for i in items] == [None] * 7  # which proposal it was cannot be told
    else:
        assert items[0]["progress"] == "range_admitted" and items[0][unknown] is None


def test_s1_a_workflow_is_linked_only_when_the_ledger_holds_it(copy: World) -> None:
    known, missing = (f"pipeline-anomaly-000000000{n}-000000000{n}-00000000{n}" for n in (1, 2))
    for index, workflow in enumerate((known, missing)):
        detail = of(copy, SEARCH, "tuning_trial")[index]
        detail["workflow"] = {"workflow_id": workflow, "engine": "temporal"}
        set_detail(copy, seq_of(copy, SEARCH, "tuning_trial", index), json.dumps(detail))
    with Ledger(copy.paths.control_db) as led:
        led.record("pipeline_workflow", known, "workflow_started", "t", run_id="r")
    points = answer(copy, SEARCH)["iterations"][1:4]
    assert [(p["workflow_id"], p["workflow_recorded"]) for p in points[:2]] == [
        (known, True),
        (missing, False),
    ]


def test_s1_only_the_newest_proposals_are_listed_and_the_rest_counted(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(loop_detail, "MAX_ITERATIONS", 2)
    doc = answer(world, PLAIN)
    assert [i["proposal"] for i in doc["iterations"]] == [5, 6] and doc["iterations_not_listed"] == 5
    assert number(doc["iteration_count"]) == 7


def test_s1_more_parameters_than_listed_are_counted(copy: World) -> None:
    detail = of(copy, PLAIN, "proposal")[2]
    detail["hypothesis"]["scope"]["params"] = {f"train.x{i}": i for i in range(loop_detail.MAX_PARAMS + 3)}
    set_detail(copy, seq_of(copy, PLAIN, "proposal", 2), json.dumps(detail))
    h = answer(copy, PLAIN)["iterations"][2]["hypothesis"]
    assert len(h["params"]) == loop_detail.MAX_PARAMS and h["params_not_listed"] == 3


# ----------------------------------------------------------------------------- S1: the stores


def route(client: TestClient, loop: str = PLAIN) -> int:
    got = client.get(f"/api/development/{loop}")
    assert leaked(got.text) == []
    if got.status_code == 503:
        assert got.json()["error"] == "loop_unavailable"
    return got.status_code


def test_s1_an_unknown_loop_is_404_a_wrong_shape_422_and_nothing_writes(
    world: World, client_of: Callable[[Path], TestClient]
) -> None:
    client = client_of(world.root)
    before = hashlib.sha256(world.paths.control_db.read_bytes()).hexdigest()
    assert route(client) == 200
    assert route(client, "exploop-req-plain-2") == 404
    for bad in (
        "devloop-Y05-1",
        "exploop-req-plain",
        "exploop-" + "a" * 90 + "-1",
        "EXPLOOP-X-1",
        "req-plain",
    ):
        assert route(client, bad) == 422, bad
    assert client.get(f"/api/development/{PLAIN}?project=anomaly").status_code == 422
    for method in ("post", "put", "patch", "delete"):
        got = client.request(method.upper(), f"/api/development/{PLAIN}", headers={"Origin": BASE})
        assert got.status_code in (403, 404, 405), (method, got.status_code)
    assert hashlib.sha256(world.paths.control_db.read_bytes()).hexdigest() == before


def test_s1_the_reader_cannot_write_or_read_a_column_it_does_not_list(world: World) -> None:
    with loop_detail.open_ledger(world.paths) as conn:
        assert conn.execute("SELECT count(*) FROM events").fetchone()[0] > 0
        for sql in (
            "SELECT actor FROM events",
            "SELECT hash FROM events",
            "SELECT * FROM events",
            "SELECT request_id FROM requests",
            "INSERT INTO events(ts) VALUES ('x')",
            "DELETE FROM events",
            "ATTACH DATABASE ':memory:' AS other",
            "PRAGMA query_only=0",
        ):
            with pytest.raises(sqlite3.DatabaseError):
                conn.execute(sql).fetchall()
    assert set(loop_detail.ALLOWED) == {"events"} and "actor" not in loop_detail.ALLOWED["events"]


def _symlink_db(paths: FactoryPaths) -> None:
    real = paths.control_db.with_name("elsewhere.sqlite")
    paths.control_db.rename(real)
    paths.control_db.symlink_to(real)


def _symlink_factory(paths: FactoryPaths) -> None:
    real = paths.factory.with_name("factory-elsewhere")
    paths.factory.rename(real)
    paths.factory.symlink_to(real, target_is_directory=True)


def _sidecar(suffix: str, kind: str) -> Callable[[FactoryPaths], None]:
    def make(paths: FactoryPaths) -> None:
        sidecar = paths.control_db.with_name(paths.control_db.name + suffix)
        sidecar.unlink(missing_ok=True)
        if kind == "fifo":
            os.mkfifo(sidecar)
        elif kind == "link":
            sidecar.symlink_to(paths.control_db)
        else:
            sidecar.mkdir()

    return make


def _replace(content: Callable[[Path], None]) -> Callable[[FactoryPaths], None]:
    def make(paths: FactoryPaths) -> None:
        for suffix in ("", "-wal", "-shm", "-journal"):
            paths.control_db.with_name(paths.control_db.name + suffix).unlink(missing_ok=True)
        content(paths.control_db)

    return make


@pytest.mark.timeout(60)  # a pipe that is opened would block for ever
@pytest.mark.parametrize(
    "breaking",
    [
        pytest.param(_symlink_db, id="linked_ledger"),
        pytest.param(_symlink_factory, id="linked_directory"),
        pytest.param(_sidecar("-wal", "fifo"), id="pipe_wal"),
        pytest.param(_sidecar("-shm", "fifo"), id="pipe_shm"),
        pytest.param(_sidecar("-journal", "fifo"), id="pipe_journal"),
        pytest.param(_sidecar("-journal", "link"), id="linked_journal"),
        pytest.param(_sidecar("-journal", "dir"), id="directory_journal"),
        pytest.param(_replace(lambda p: None), id="no_ledger"),
        pytest.param(_replace(lambda p: p.mkdir()), id="ledger_is_a_directory"),
        pytest.param(_replace(lambda p: os.mkfifo(p)), id="ledger_is_a_pipe"),
        pytest.param(_replace(lambda p: p.write_bytes(b"not a database " * 100)), id="not_sqlite"),
        pytest.param(
            _replace(lambda p: sqlite3.connect(p).execute("CREATE TABLE other(x)").connection.commit()),
            id="no_events_table",
        ),
    ],
)
def test_s1_a_ledger_that_cannot_be_trusted_is_unreadable_never_not_found(
    copy: World, breaking: Callable[[FactoryPaths], None]
) -> None:
    breaking(copy.paths)
    with pytest.raises(StoreUnreadable):
        loop_detail.loop_detail(ReadModels(copy.paths), PLAIN)
    with pytest.raises(StoreUnreadable):  # also for an id that names nothing: nothing can be said of it
        loop_detail.loop_detail(ReadModels(copy.paths), "exploop-req-nobody-1")


def test_s1_the_route_says_unavailable_for_an_unreadable_ledger(
    copy: World, client_of: Callable[[Path], TestClient]
) -> None:
    client = client_of(copy.root)
    _sidecar("-journal", "dir")(copy.paths)
    assert route(client) == 503


def test_s1_a_refused_start_is_no_loop_and_a_loop_without_its_first_event_is_unreadable(copy: World) -> None:
    rm = ReadModels(copy.paths)
    with Ledger(copy.paths.control_db) as led:
        led.record(store.ENTITY, "exploop-req-refused-1", "start_refused", "t", reason=CANARIES[0], detail={})
    assert loop_detail.loop_detail(rm, "exploop-req-refused-1") is None
    damage(copy, "UPDATE events SET kind='other' WHERE seq=?", (seq_of(copy, PLAIN, "created"),))
    with pytest.raises(StoreUnreadable):
        loop_detail.loop_detail(rm, PLAIN)


def test_s1_the_owners_events_are_all_folded() -> None:
    """Every event kind the owner's fold reads is one the console knows (a new one would otherwise be ignored)."""
    text = (SRC_PY / "loops" / "experiment" / "store.py").read_text(encoding="utf-8")
    body = text[text.index("def fold(") : text.index("def loops_for(")]
    named = set(re.findall(r'kind == "([a-z_]+)"', body))
    for group in re.findall(r"kind in \(([^)]*)\)", body):
        named |= set(re.findall(r'"([a-z_]+)"', group))
    assert len(named) >= 20 and named == set(loop_detail.FOLDED_KINDS), named ^ set(loop_detail.FOLDED_KINDS)


def test_s1_the_vocabularies_are_the_owners() -> None:
    sources = [
        SRC_PY / "loops" / "experiment" / "scope.py",
        SRC_PY / "tuning" / "space.py",
        SRC_PY / "loops" / "experiment" / "controller.py",
    ]
    codes: set[str] = set()
    for path in sources:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            called = isinstance(node, ast.Call) and getattr(node.func, "id", "") == "Refusal"
            if called and node.args and isinstance(node.args[0], ast.Constant):
                codes.add(node.args[0].value)
            if isinstance(node, ast.Dict):
                for k, v in zip(node.keys, node.values, strict=True):
                    if isinstance(k, ast.Constant) and k.value == "code" and isinstance(v, ast.Constant):
                        codes.add(v.value)
        if path.name != "controller.py":  # the helpers that return a code (`path_category`, `classify_path`)
            for fn in ast.walk(tree):
                if isinstance(fn, ast.FunctionDef) and fn.name in ("path_category", "classify_path"):
                    codes |= {
                        n.value.value
                        for n in ast.walk(fn)
                        if isinstance(n, ast.Return)
                        and isinstance(n.value, ast.Constant)
                        and isinstance(n.value.value, str)
                    }
    codes |= {"wrong_type", "out_of_range"}  # `Tunable.problem`
    assert 'or "not_in_space"' in (SRC_PY / "tuning" / "space.py").read_text(encoding="utf-8")
    codes.add("not_in_space")  # (the fallback of a point's check, not a literal first argument)
    assert len(codes) >= 25 and codes | {"other"} == set(get_args(lm.LoopRefusalCode)), codes ^ set(
        get_args(lm.LoopRefusalCode)
    )
    assert set(get_args(Verdict)) == set(get_args(lm.LoopVerdict))
    controller = (SRC_PY / "loops" / "experiment" / "controller.py").read_text(encoding="utf-8")
    outcomes = set(re.findall(r'outcome="([a-z_]+)"', controller))
    assert outcomes | {"other"} == set(get_args(lm.LoopOutcome))
    assert {DeterministicProposer.kind, ClaudeProposer.kind, "optuna", "other"} == set(
        get_args(lm.LoopProposer)
    )
    assert 'source="optuna"' in controller
    for case in CASES:
        module = case_module(case)
        keys = set(module.MODELS) | set(getattr(module, "BOOSTER_MODELS", {}))
        assert set(lm.CASE_MODEL_KEYS[case]) == keys, case
        assert {t.model for t in scope.TUNABLES.get(case, ())} <= keys | set(vocab.CASE_MODELS[case]), case
        metric = yaml.safe_load(
            (ROOT / "contracts" / "cases" / case / "evaluation.yaml").read_text(encoding="utf-8")
        )["primary_metric"]["name"]
        assert metric in METRIC_NAMES, case


def test_s1_no_field_of_the_answer_can_hold_a_sentence() -> None:
    models = [getattr(lm, name) for name in lm.__all__ if name.startswith("Loop")]
    assert len(models) >= 6
    names = {f for m in models for f in m.model_fields}
    for banned in (
        "observation",
        "change",
        "mechanism",
        "refute_if",
        "reason",
        "claim",
        "detail",
        "actor",
        "assessment",
        "log_ref",
        "paths",
    ):
        assert banned not in names, banned


# ----------------------------------------------------------------------------- S2: the search


def test_s2_the_search_of_a_loop_shows_the_recorded_trials_optimistic(world: World) -> None:
    doc = answer(world, SEARCH)
    assert doc["search_state"] == "read" and number(doc["withheld_values"]) == 0
    found = doc["search"]
    records = [e["record"] for e in of(world, SEARCH, "tuning_trial")]
    assert [t["dev_value"]["value"] for t in found["trials"]] == [r["value"] for r in records] and len(
        records
    ) == 3
    assert [t["params"] for t in found["trials"]] == [
        [{"path": PARAM, "setting": r["params"][PARAM]}] for r in records
    ]
    assert found["dev_values_optimistic"] is True
    assert "optimistic" in found["best_dev_value"]["note"] and found["best_dev_value"]["n"] == 3
    assert number(found["best_dev_value"]) == max(r["value"] for r in records)
    listed = search.searches(ReadModels(world.paths), wm.SearchQuery()).model_dump(mode="json")["items"]
    (same,) = [i for i in listed or [] if i["loop_id"] == SEARCH]
    for key in ("trials", "best_trial", "best_dev_value", "ranges", "adopted_chain", "stop_reason", "study"):
        assert found[key] == same[key], key  # the same rules as the Search screen
    assert progress(doc)[0] == "range_admitted" and progress(doc)[-1] == "proposer_stop"
    assert doc["iterations"][0]["range_points"] == 3 and doc["iterations"][0]["range_closed"] is True
    points = doc["iterations"][1:4]
    assert [p["proposer"] for p in points] == ["optuna"] * 3
    assert [p["study_trial"] for p in points] == [0, 1, 2] and [p["range_proposal"] for p in points] == [
        0
    ] * 3
    assert [p["study_status"] for p in points] == ["complete"] * 3
    assert all(
        p["workflow_id"] is None or p["workflow_recorded"] is False for p in points
    )  # (no real workflow ran)


def test_s2_search_values_outside_the_owners_bounds_are_left_out_and_counted(copy: World) -> None:
    seq = seq_of(copy, SEARCH, "tuning_trial", 0)
    detail = of(copy, SEARCH, "tuning_trial")[0]
    detail["record"]["params"] = {
        PARAM: int(CARD),
        "train.canaryy34.x": int(CARD),
        "train.iforest.max_features": 0.5,
    }
    set_detail(copy, seq, json.dumps(detail))
    created = of(copy, SEARCH, "created")[0]
    created["tuning"]["seed"] = int(CARD)
    set_detail(copy, seq_of(copy, SEARCH, "created"), json.dumps(created))
    doc = answer(copy, SEARCH)
    assert doc["search"]["trials"][0]["params"] == [{"path": "train.iforest.max_features", "setting": 0.5}]
    assert doc["search"]["seed"] is None
    assert number(doc["withheld_values"]) == 3 and leaked(json.dumps(doc)) == []


def test_s2_an_incomplete_record_is_not_summarised_as_a_search(copy: World) -> None:
    set_detail(copy, seq_of(copy, SEARCH, "tuning_trial", 1), "{")
    doc = answer(copy, SEARCH)
    assert (doc["search_state"], doc["search"]) == ("incomplete", None)
    assert doc["withheld_values"]["state"] == "not_measured"
    assert progress(doc)[1:4] != ["unknown"] * 3  # the decisions of the points still stand


def test_s2_one_trial_that_cannot_be_shown_refuses_it_and_the_best(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = search._trial_item

    def broken(proposal: int, *args: Any) -> Any:
        if proposal == 2:
            raise ValueError(CANARIES[0])
        return real(proposal, *args)

    monkeypatch.setattr(search, "_trial_item", broken)
    found = answer(world, SEARCH)["search"]
    assert [t["dev_value"]["state"] for t in found["trials"]] == ["measured", "refused", "measured"]
    assert found["best_trial"] is None and found["best_dev_value"]["state"] == "refused"


@pytest.mark.timeout(60)
@pytest.mark.parametrize(
    ("breaking", "state"),
    [
        ("pipe_journal", "unreadable"),
        ("pipe_wal", "unreadable"),
        ("linked_journal", "refused"),
        ("directory_is_a_file", "unreadable"),
        ("db_is_a_pipe", "unreadable"),
        ("absent", "missing"),
    ],
)
def test_s2_the_study_database_is_opened_only_with_regular_files(
    copy: World, breaking: str, state: str
) -> None:
    db = copy.paths.factory / "tuning" / "anomaly.db"
    assert db.is_file()
    if breaking.startswith("pipe_"):
        os.mkfifo(db.with_name(db.name + "-" + breaking.removeprefix("pipe_")))
    elif breaking == "linked_journal":
        db.with_name(db.name + "-journal").symlink_to(db)
    elif breaking == "directory_is_a_file":
        shutil.rmtree(db.parent)
        db.parent.write_text("x")
    else:
        db.unlink()
        if breaking == "db_is_a_pipe":
            os.mkfifo(db)
    found = answer(copy, SEARCH)["search"]
    assert found["study"]["db"] == state
    assert found["study"]["db_trials"]["value"] is None  # never a measured 0
    assert len(found["trials"]) == 3  # the trials are the ledger's


# ----------------------------------------------------------------------------- S2: the screen

SCREEN_FILE = "src/views/LoopDetail.test.tsx"


def require_toolchain() -> None:
    problems = []
    if shutil.which("node") is None:
        problems.append("node is not on PATH")
    if shutil.which("npm") is None:
        problems.append("npm is not on PATH")
    if not (CONSOLE / "node_modules" / ".package-lock.json").is_file():
        problems.append("console/node_modules is missing")
    assert not problems, (
        "Y34 tests need the frontend toolchain, not a skip: "
        + "; ".join(problems)
        + ". A human installs Node (^22.13 or ^24); then run `make console-setup`."
    )


@pytest.fixture(scope="module")
def vitest(tmp_path_factory: pytest.TempPathFactory) -> list[dict[str, str]]:
    """The Vitest tests of the loop screen, run once per pytest session."""
    require_toolchain()
    base = tmp_path_factory.getbasetemp()
    shared = base.parent if os.environ.get("PYTEST_XDIST_WORKER") else base
    cache = shared / "y34-vitest-result.json"
    with FileLock(str(shared / "y34-vitest.lock"), timeout=600):
        if not cache.is_file():
            out = tmp_path_factory.mktemp("y34-vitest") / "report.json"
            env = offline_env(os.environ, sys.executable)
            for name in os.environ:
                if name.endswith("_LIVE_FIXTURES"):
                    env.pop(name, None)
            run = subprocess.run(
                [
                    "npx",
                    "--no-install",
                    "vitest",
                    "run",
                    SCREEN_FILE,
                    "--reporter=json",
                    f"--outputFile={out}",
                ],
                cwd=CONSOLE,
                env=env,
                capture_output=True,
                text=True,
                timeout=480,
                check=False,
            )
            assert out.is_file(), f"vitest wrote no report (exit {run.returncode}): {run.stderr[-800:]}"
            report = json.loads(out.read_text(encoding="utf-8"))
            tests = [
                {"name": t["fullName"], "status": t["status"]}
                for s in report["testResults"]
                for t in s["assertionResults"]
            ]
            assert run.returncode == 0 and report["numFailedTests"] == 0, [
                t for t in tests if t["status"] != "passed"
            ][:5]
            assert report["numPendingTests"] == 0, "a LoopDetail test was skipped"
            cache.write_text(json.dumps(tests), encoding="utf-8")
    loaded = json.loads(cache.read_text(encoding="utf-8"))
    assert isinstance(loaded, list) and loaded
    return loaded


@pytest.mark.parametrize(
    "title",
    [
        "shows per proposal what became of it, its dev values (optimistic) and why the loop stopped",
        "never shows the words of a hypothesis: markers and lengths, and a withheld value without the value",
        "shows the search with the rules of the Search screen: the trials, their trend, marked optimistic",
        "fewer than two trials with a value is not a trend: nothing is connected",
        "a partly unreadable loop says what is not read, refused or unknown, and shows no 0 for it",
        "with a count that is not measured an empty list is not said to be none",
        "always shows the optimism notice: while loading",
        "always shows the optimism notice: when the console answers 503",
        "a 503 is named as unavailable, and a 404 as not found, with the way back",
        "an id that is not an experiment loop is refused before any request",
        "every message of the view is rendered by a state here",
        "has no text written into its source: every text is a message",
    ],
)
def test_s2_the_screen(vitest: list[dict[str, str]], title: str) -> None:
    hits = [t for t in vitest if title in t["name"]]
    assert hits and all(t["status"] == "passed" for t in hits), (title, hits)
