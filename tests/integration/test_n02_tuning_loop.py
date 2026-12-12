"""N02-S2 and N02-S3 (ADR-0069): Optuna inside the experiment loop; one trial = one pipeline workflow.

The projects are temporary: the anomaly fixture project (`testing.anomaly.make_project`, 4000 synthetic
readings so that dev has enough failures for the contract's `min_samples`) with a copy of the repository's
policy files. Almost every test uses a STAND-IN trial runner (`Trainer`): it writes dev predictions whose
quality is a known function of the params the loop rendered into the workspace, so a search is fast and its
points, values and decisions can be checked against numbers computed here (sklearn / numpy), not the loop's.
`Trainer` replaces only what runs the pipeline; the controller, the ledger, the budget, the scope check, the
Optuna study and the dev-only objective are the real ones. One slow test runs real pipeline workflows
(Temporal) to show each trial is one workflow run in the loop's workspace. Fixture numbers are structure
checks, never performance evidence. Nothing here uses the network or prints rows, labels or prompts.

S2  the trial cap, the time and memory limits, the stall of three improvements and the kill switch stop the
    search; a failed or cancelled trial is told to the study as such and written to the ledger as typed JSON
S3  the loop ends at ONE frozen candidate; acceptance data is never read and nothing is submitted to the
    acceptance intake; the intake rules (1 request 2 candidates, 1 candidate once) are the same afterwards
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil
import pytest
import yaml
from sklearn.metrics import average_precision_score

from mlops_factory.canonical import digest_file, digest_json
from mlops_factory.contracts.contracts import DataContract, EvaluationContract, ExperimentContractV2
from mlops_factory.contracts.registry import load_document
from mlops_factory.control.budget import STOP_FLAG, Budget
from mlops_factory.control.ledger import Ledger
from mlops_factory.evaluation.intake import EvaluationRefused, Intake
from mlops_factory.loops.experiment import proposers, scope, store, workspace
from mlops_factory.loops.experiment.controller import ExperimentConfig, ExperimentLoop
from mlops_factory.loops.experiment.hypothesis import SCHEMA
from mlops_factory.loops.experiment.proposers import ClaudeProposer, DeterministicProposer
from mlops_factory.paths import FactoryPaths
from mlops_factory.pipelines.runner import case_params, render
from mlops_factory.profiles import PROFILES
from mlops_factory.testing import anomaly_demo as ta
from mlops_factory.testing.kits import loops as testkit
from mlops_factory.tuning.space import build_space
from mlops_factory.tuning.study import (
    StudyRefusal,
    TrialRecord,
    TuningStudy,
    pickle_free,
    reproduce_params,
    settle_orphan_trial,
)

REPO = Path(__file__).resolve().parents[2]
ROWS = 4000
WEAK = {"n_estimators": 10, "max_samples": 16, "max_features": 0.1}
BOUNDS = {t.path: (t.low, t.high) for t in scope.TUNABLES["anomaly_demo"]}
STOP = {"action": "stop", "reason": "nothing more worth a trial"}
GIB = 1024**3

pytestmark = [pytest.mark.timeout(600)]


# -------------------- the stand-in pipeline


def quality(params: dict[str, Any]) -> float:
    """How well the stand-in 'forest' separates failures: increasing in each iforest param."""
    f = params["train"]["iforest"]
    return (
        4.0
        * (math.log(f["n_estimators"]) / math.log(1000))
        * (0.5 + 0.5 * f["max_features"])
        * min(1.0, math.log(f["max_samples"]) / math.log(512))
    )


class Trainer:
    """A trial runner (`TrialRunner`) that does not start Temporal: it reads the params the controller
    rendered into the workspace, writes the dev predictions a model of that quality would, and a record
    like the pipeline runner's (workflow id derived from the params). `script` maps (trial, attempt) to a
    behaviour: bug, transient, timeout, rss, stop, or ("wall", seconds)."""

    def __init__(self, root: Path, *, flat: bool = False, script: dict[tuple[int, int], Any] | None = None):
        self.root = root
        self.flat = flat
        self.script = script or {}
        self.calls: list[dict[str, Any]] = []
        dev = pd.read_parquet(FactoryPaths(root).data / "splits" / "anomaly_demo" / "dev.parquet")
        self.ids = dev["row_id"].astype(str).to_numpy()
        self.y = dev["Machine failure"].to_numpy(float)

    def __call__(self, ws: Path, case: str, **kw: Any) -> workspace.TrialRun:
        log: Path = kw["log"]
        trial, attempt = int(log.name.split("-")[1]), int(log.name.split("-a")[1].split(".")[0])
        params = yaml.safe_load((ws / "pipelines" / case / "params.yaml").read_text())
        self.calls.append(
            {
                "trial": trial,
                "attempt": attempt,
                "params": params["train"]["iforest"],
                "rss_limit": kw.get("rss_limit"),
            }
        )
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("stand-in trial\n")
        kw["on_start"](os.getpid(), psutil.Process().create_time())
        what = self.script.get((trial, attempt), "ok")
        if what == "bug":
            return workspace.TrialRun(1, 0.1, 0.0, failure_class="implementation_bug")
        if what == "transient":
            return workspace.TrialRun(1, 0.1, 0.0, failure_class="infrastructure_transient", transient=True)
        if what == "timeout":
            return workspace.TrialRun(None, kw["timeout"], 1.0, timed_out=True, failure_class="timeout")
        if what == "rss":
            return workspace.TrialRun(
                None,
                1.0,
                1.0,
                rss_exceeded=True,
                peak_rss_bytes=kw["rss_limit"] + 1,
                failure_class="compute_resource",
            )
        if what == "stop":
            with Ledger(FactoryPaths(self.root).control_db) as led:
                Budget(led).set_flag(STOP_FLAG, "1", actor="operator", reason="operator stop (test)")
            return workspace.TrialRun(None, 0.1, 0.1, interrupted=True, failure_class="cancelled")
        seed = 7 if self.flat else int(digest_json(params)[7:15], 16)
        q = 1.0 if self.flat else quality(params)
        score = self.y * q + np.random.default_rng(seed).normal(size=len(self.y))
        w = FactoryPaths(ws).work / case
        (w / "predictions" / "iforest").mkdir(parents=True, exist_ok=True)
        (w / "model" / "iforest").mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"row_id": self.ids, "score": score}).to_parquet(
            w / "predictions" / "iforest" / "dev.parquet"
        )
        key = digest_json(params)
        (w / "model" / "iforest" / "train.json").write_text(
            json.dumps({"mlflow_run_id": "stand-in", "trial_key": key})
        )
        (w / "trial-run.json").write_text(
            json.dumps(
                {
                    "workflow_id": "pipeline-" + key[7:23],
                    "run_id": "run-" + key[7:15],
                    "disposition": "started",
                    "ran": ["train", "predict_dev"],
                    "cache_hits": [],
                    "stage_cache_keys": {"train": key},
                }
            )
        )
        wall = float(what[1]) if isinstance(what, tuple) else 0.2
        return workspace.TrialRun(0, wall, 0.2, ran=["train", "predict_dev"])


def _policy(root: Path) -> None:
    (root / "contracts" / "policy").mkdir(parents=True, exist_ok=True)
    for name in ("budgets.yaml", "operations.yaml"):
        shutil.copy(REPO / "contracts" / "policy" / name, root / "contracts" / "policy" / name)


@pytest.fixture(scope="module")
def base(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = ta.make_project(tmp_path_factory.mktemp("n02-int"), n=ROWS)
    _policy(root)
    return root


def project(base_root: Path, tmp_path: Path, *, iforest: dict[str, Any] | None = None) -> Path:
    dst = tmp_path / "proj"
    shutil.copytree(base_root, dst, symlinks=True)
    if iforest is not None:
        p = case_params("anomaly_demo")
        p["train"]["iforest"] = dict(iforest)
        render(dst, "anomaly_demo", p)
    return dst


def search(root: Path, request: str, proposer: Any, runner: Any, **kw: Any) -> dict[str, Any]:
    cfg = ExperimentConfig(
        **{"case": "anomaly_demo", "request": request, "profile": "lite", "tuning": True, **kw}
    )
    return ExperimentLoop(root, cfg, proposer, runner=runner).run()


def events(root: Path, loop: str) -> list[dict[str, Any]]:
    with Ledger(FactoryPaths(root).control_db) as led:
        return store.events(led, loop)


def of(evs: list[dict[str, Any]], kind: str) -> list[dict[str, Any]]:
    return [e["detail"] for e in evs if e["kind"] == kind]


def tuned(evs: list[dict[str, Any]]) -> list[TrialRecord]:
    """The typed records the ledger holds, validated by the same model the study writes them with."""
    return [TrialRecord.model_validate(d["record"]) for d in of(evs, "tuning_trial")]


def study_records(root: Path, evs: list[dict[str, Any]], profile: str = "lite") -> list[TrialRecord]:
    """The study's own records, read from the project's DB through the public API (a second handle)."""
    study = reopen(root, evs, profile)
    try:
        return study.trial_records()
    finally:
        study.close()


def reopen(root: Path, evs: list[dict[str, Any]], profile: str = "lite") -> TuningStudy:
    admitted = of(evs, "range_admitted")[-1]
    d = REPO / "contracts" / "cases" / "anomaly_demo"
    exp = load_document(root / "contracts" / "cases" / "anomaly_demo" / "experiment.v2.yaml")
    ev, data = load_document(d / "evaluation.yaml"), load_document(d / "data.yaml")
    assert isinstance(exp, ExperimentContractV2)
    assert isinstance(ev, EvaluationContract) and isinstance(data, DataContract)
    space = build_space(
        "anomaly_demo",
        "iforest",
        exp,
        forbidden_columns=data.forbidden_features,
        narrowing=admitted["ranges"],
        paths=list(admitted["ranges"]),
    )
    return TuningStudy.open(
        FactoryPaths(root),
        experiment=exp,
        evaluation=ev,
        data=data,
        space=space,
        profile=profile,
        request_id=events_request(evs),
    )


def events_request(evs: list[dict[str, Any]]) -> str:
    return str(evs[0]["detail"]["request"])


def dev_truth(root: Path) -> tuple[np.ndarray, np.ndarray]:
    dev = pd.read_parquet(FactoryPaths(root).data / "splits" / "anomaly_demo" / "dev.parquet")
    dev = dev.assign(row_id=dev["row_id"].astype(str)).sort_values("row_id")
    return dev["row_id"].to_numpy(), dev["Machine failure"].to_numpy(float)


def independent_ap(root: Path, outputs: dict[str, Any]) -> float:
    """Average precision of a stored trial output, computed here from the file and the project's dev split."""
    ids, y = dev_truth(root)
    stored = outputs["predictions"]
    file = FactoryPaths(root).factory / stored["ref"]
    assert digest_file(file) == stored["digest"]
    pred = pd.read_parquet(file).assign(row_id=lambda d: d["row_id"].astype(str)).set_index("row_id")
    return float(average_precision_score(y, pred.loc[ids, "score"].to_numpy(float)))


def points(evs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r["tuning"]["params"] for r in of(evs, "proposal") if isinstance(r.get("tuning"), dict)]


def reservations(root: Path, loop: str) -> dict[str, dict[str, Any]]:
    with Ledger(FactoryPaths(root).control_db) as led:
        rows = led.conn.execute(
            "SELECT idempotency_key, state, amounts_json FROM reservations WHERE idempotency_key LIKE ?",
            (f"{loop}:%",),
        ).fetchall()
    return {
        r["idempotency_key"]: {"state": r["state"], "amounts": json.loads(r["amounts_json"])} for r in rows
    }


def usage(root: Path, request: str) -> dict[str, float]:
    with Ledger(FactoryPaths(root).control_db) as led:
        used, _ = Budget(led).usage(f"request:{request}")
    return used


def set_stop(root: Path, value: str) -> None:
    with Ledger(FactoryPaths(root).control_db) as led:
        Budget(led).set_flag(STOP_FLAG, value, actor="operator", reason="operator stop (test)")


# -------------------- S2: the study is the loop's


def test_each_point_comes_from_the_study_runs_as_a_trial_and_is_recorded_as_typed_json(
    base: Path, tmp_path: Path
) -> None:
    root = project(base, tmp_path / "a", iforest=WEAK)
    trainer = Trainer(root)
    out = search(root, "req-s2", DeterministicProposer(), trainer)
    assert out["final"]["reason"] == "trial_cap" and out["state"] in ("frozen", "kept")
    evs = events(root, out["loop"])
    paths = FactoryPaths(root)

    # the profile's cap (lite: 3) is the number of trials, and nothing else decided it
    assert PROFILES["lite"].max_trials_per_request == 3
    assert [t["trial"] for t in out["trials"]] == [0, 1, 2, 3]
    assert usage(root, "req-s2")["trials"] == 3.0
    # proposals: the deterministic range (admitted, no trial), then one point per trial from the study
    props = of(evs, "proposal")
    assert [p["source"] for p in props] == ["deterministic", "optuna", "optuna", "optuna"]
    assert len(of(evs, "range_admitted")) == 1 and of(evs, "range_admitted")[0]["proposal"] == 0
    assert [t["proposal"] for t in of(evs, "trial_admitted")][1:] == [1, 2, 3]
    # each point is inside the TUNABLES range, drawn by the study (study trial n = trial n+1), and is
    # exactly what the trial ran (the stand-in read the params from the workspace)
    pts = points(evs)
    assert len(pts) == 3
    for i, p in enumerate(pts):
        assert sorted(p) == sorted(BOUNDS)
        for path, v in p.items():
            assert scope.tunables("anomaly_demo")[path].problem(v) is None, (path, v)
        assert trainer.calls[i + 1]["params"] == {k.rsplit(".", 1)[1]: v for k, v in p.items()}
        assert of(evs, "trial_admitted")[i + 1]["tuning"]["trial_number"] == i
    # the typed records: the study's own records equal what the ledger kept, in the same JSON model
    recs = tuned(evs)
    assert [r.tuning.trial_number for r in recs] == [0, 1, 2] and all(r.state == "complete" for r in recs)
    assert recs == study_records(root, evs)
    assert [r.params for r in recs] == pts
    # the value told to the study is the evaluator's recomputation of the dev metric, not a reported number:
    # equal to average precision computed here from the stored file and the project's dev labels
    results = {r["trial"]: r for r in of(evs, "trial_result") if r["ok"]}
    for r, n in zip(recs, (1, 2, 3), strict=True):
        assert r.value == pytest.approx(independent_ap(root, results[n]["outputs"]), rel=1e-9)
        assert r.prediction_digest == results[n]["outputs"]["predictions"]["digest"]
        assert r.split_digest == digest_file(paths.data / "splits" / "anomaly_demo" / "dev.parquet")
        assert r.objective_split == "dev_validation" and r.value_is_optimistic_after_selection is True
        assert (r.tuning.sampler, r.tuning.parallelism, r.tuning.direction) == ("tpe", 1, "maximize")
    # the sequence is a pure function of the contract seed and the told values: rebuilt from the records alone
    space_ranges = of(evs, "range_admitted")[0]["ranges"]
    exp = load_document(root / "contracts" / "cases" / "anomaly_demo" / "experiment.v2.yaml")
    space = build_space("anomaly_demo", "iforest", exp, narrowing=space_ranges, paths=list(space_ranges))  # type: ignore[arg-type]
    assert reproduce_params(recs, space, cap=3)[:3] == pts
    # each trial is one workflow (the stand-in derives the id from the params, as the runner does)
    wf = [d["workflow"]["workflow_id"] for d in of(evs, "tuning_trial")]
    assert len(set(wf)) == 3 and all(d["workflow_problems"] == [] for d in of(evs, "tuning_trial"))
    # the budget is reserved BEFORE each trial starts, and every reservation is committed
    kinds = [(e["kind"], e["detail"].get("trial")) for e in evs]
    for n in (1, 2, 3):
        assert (
            kinds.index(("attempt_reserved", n))
            < kinds.index(("trial_started", n))
            < kinds.index(("trial_result", n))
        )
        assert reservations(root, out["loop"])[f"{out['loop']}:t{n}:a1"]["state"] == "committed"
    # the study lives in the project's own SQLite under .factory/tuning; it holds no pickle, and the project
    # holds no pickle or joblib file for it
    db = paths.factory / "tuning" / "anomaly_demo.db"
    assert db.is_file() and pickle_free(db)
    assert not [
        p for p in (paths.factory / "tuning").rglob("*") if p.suffix in (".pkl", ".pickle", ".joblib")
    ]
    # the cap is the same for the study: a fourth point is refused whatever the loop does
    study = reopen(root, evs)
    try:
        assert study.request_asked() == 3
        with pytest.raises(StudyRefusal) as exc:
            study.ask()
        assert exc.value.code == "trial_cap_reached"
    finally:
        study.close()
    # the result summary and the memory index carry the search, with the optimism notice
    assert [t["state"] for t in out["search"]["trials"]] == ["complete"] * 3
    assert out["search"]["dev_values_are_optimistic_after_selection"] is True
    assert out["chain_ok"] is True


def test_the_trial_cap_the_stagnation_limit_and_the_wall_clock_stop_the_search(
    base: Path, tmp_path: Path
) -> None:
    # (a) the cap of the request can be lowered (never raised): two trials, the study is asked twice
    root = project(base, tmp_path / "a", iforest=WEAK)
    out = search(root, "req-cap", DeterministicProposer(), Trainer(root), profile="standard", max_trials=2)
    assert out["final"]["reason"] == "trial_cap" and out["budget"]["limits"]["trials"] == 2.0
    assert [t["trial"] for t in out["trials"]] == [0, 1, 2] and len(tuned(events(root, out["loop"]))) == 2
    assert study_records(root, events(root, out["loop"]), "standard")[1].tuning.trial_number == 1

    # (b) three improvements that do not come: stop, and the study is never asked for a fourth point.
    # Flat predictions: every trial is exactly the incumbent (delta 0), so none is adopted.
    root = project(base, tmp_path / "b")
    out = search(
        root,
        "req-stall",
        DeterministicProposer(),
        Trainer(root, flat=True),
        profile="standard",
        trials_per_range=8,
    )
    assert out["state"] == "kept" and out["exit_code"] == 0 and out["incumbent_trial"] == 0
    assert out["final"]["reason"] == "stagnation" and out["final"]["stop_rule"] == {
        "stagnation": 3,
        "limit": 3,
    }
    evs = events(root, out["loop"])
    assert [d["outcome"] for d in of(evs, "decision")] == ["kept", "kept", "kept"]
    recs = study_records(root, evs, "standard")
    assert len(recs) == 3 and all(r.state == "complete" for r in recs)  # the 8-trial cap was far away
    assert out["search"]["trials"] and len(out["search"]["trials"]) == 3
    assert not (workspace.loop_dir(FactoryPaths(root), out["loop"]) / "frozen.json").exists()

    # (c) the request's wall-clock limit: the trial after the last affordable one is drawn from the study
    # but never reserved, so the study records it cancelled (not run) and the loop stops on `budget`
    root = project(base, tmp_path / "c")
    with Ledger(FactoryPaths(root).control_db) as led:
        led.create_request("req-wall", "anomaly_demo", actor="operator")
        Budget(led).set_limits(
            "request:req-wall",
            {"trials": 8, "wall_seconds": 45, "cpu_seconds": 7200, "llm_usd_estimated": 5},
            source="operator (test)",
        )
    script = {(0, 1): ("wall", 20.0), (1, 1): ("wall", 20.0)}
    out = search(root, "req-wall", DeterministicProposer(), Trainer(root, script=script), profile="standard")
    assert out["final"]["reason"] == "budget" and out["final"]["stop_rule"]["dimension"] == "wall_seconds"
    evs = events(root, out["loop"])
    recs = tuned(evs)
    assert [r.state for r in recs] == ["complete", "cancelled"] and recs[1].outcome_reason == "not_run"
    assert [t["trial"] for t in out["trials"]] == [0, 1]  # the cancelled point never became a trial
    assert not [k for k, r in reservations(root, out["loop"]).items() if r["state"] == "reserved"]
    assert usage(root, "req-wall")["trials"] == 1.0  # the unreserved point consumed no trial budget


def test_a_trial_that_runs_out_of_time_or_memory_fails_in_the_study_and_the_ledger(
    base: Path, tmp_path: Path
) -> None:
    # the loop hands the trial runner the memory limit of the profile (lite: the 2 GiB Factory target);
    # the operator can lower it, never raise it
    root = project(base, tmp_path / "a", iforest=WEAK)
    trainer = Trainer(root, script={(2, 1): "rss"})
    out = search(root, "req-rss", DeterministicProposer(), trainer)
    assert {c["rss_limit"] for c in trainer.calls if c["trial"] >= 1} == {2 * GIB}
    evs = events(root, out["loop"])
    assert [(f["trial"], f["failure_class"], f["attempts"]) for f in of(evs, "trial_failed")] == [
        (2, "compute_resource", 1)
    ]
    result = next(r for r in of(evs, "trial_result") if r["trial"] == 2)
    assert result["rss_exceeded"] is True and result["peak_rss_bytes"] == 2 * GIB + 1 and not result["ok"]
    recs = tuned(evs)
    assert [(r.state, r.outcome_reason) for r in recs] == [
        ("complete", None),
        ("failed", "compute_resource"),
        ("complete", None),
    ]
    assert recs == study_records(root, evs)
    assert (
        out["stagnation"] >= 1 and usage(root, "req-rss")["trials"] == 3.0
    )  # a failed trial uses up the cap

    root = project(base, tmp_path / "b")
    trainer = Trainer(root, script={(1, 1): "rss"})
    out = search(root, "req-rss2", DeterministicProposer(), trainer, rss_limit_bytes=512 * 1024**2)
    assert {c["rss_limit"] for c in trainer.calls if c["trial"] >= 1} == {512 * 1024**2}
    raised = Trainer(project(base, tmp_path / "c"))
    search(raised.root, "req-rss3", DeterministicProposer(), raised, rss_limit_bytes=64 * GIB)
    assert {c["rss_limit"] for c in raised.calls if c["trial"] >= 1} == {2 * GIB}

    # time: the run reports a timeout; that is a failure of the trial (never retried), told to the study
    root = project(base, tmp_path / "d")
    out = search(root, "req-time", DeterministicProposer(), Trainer(root, script={(1, 1): "timeout"}))
    evs = events(root, out["loop"])
    assert [(f["trial"], f["failure_class"], f["retries_exhausted"]) for f in of(evs, "trial_failed")] == [
        (1, "timeout", False)
    ]
    assert tuned(evs)[0].state == "failed" and tuned(evs)[0].outcome_reason == "timeout"
    assert not of(evs, "retry")


def test_the_session_memory_limit_stops_a_process_that_exceeds_it(tmp_path: Path) -> None:
    """`workspace.bounded` with `rss_limit` (the real enforcement a search trial runs under)."""
    code = "import time; x = b'x' * (300 * 1024**2); time.sleep(60)"
    t0 = time.monotonic()
    run = workspace.bounded(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env={"PATH": os.environ["PATH"]},
        log=tmp_path / "rss.log",
        timeout=60,
        cpu_limit=None,
        should_stop=lambda: False,
        on_start=lambda *_: None,
        poll=0.05,
        grace=1.0,
        rss_limit=150 * 1024**2,
    )
    assert run.rss_exceeded and not run.timed_out and time.monotonic() - t0 < 30
    assert run.peak_rss_bytes > 150 * 1024**2
    assert workspace.classify(run.exit_code, "", timed_out=False, interrupted=False, rss_exceeded=True) == (
        "compute_resource",
        False,
    )
    assert not workspace.TrialRun(0, 1.0, 1.0, rss_exceeded=True).ok
    # below the limit it is not stopped, and the peak is still reported
    quiet = workspace.bounded(
        [sys.executable, "-c", "x = b'x' * (20 * 1024**2)"],
        cwd=tmp_path,
        env={"PATH": os.environ["PATH"]},
        log=tmp_path / "ok.log",
        timeout=60,
        cpu_limit=None,
        should_stop=lambda: False,
        on_start=lambda *_: None,
        rss_limit=4 * GIB,
    )
    assert quiet.exit_code == 0 and not quiet.rss_exceeded and quiet.peak_rss_bytes >= 0


def test_a_failed_trial_and_a_retried_trial_are_told_to_the_study_once_and_correctly(
    base: Path, tmp_path: Path
) -> None:
    root = project(base, tmp_path / "a", iforest=WEAK)
    trainer = Trainer(root, script={(1, 1): "transient", (2, 1): "bug"})
    out = search(root, "req-fail", DeterministicProposer(), trainer)
    evs = events(root, out["loop"])
    # trial 1: a transient infrastructure failure is a new attempt of the SAME trial and point
    first = [c for c in trainer.calls if c["trial"] == 1]
    assert [c["attempt"] for c in first] == [1, 2] and first[0]["params"] == first[1]["params"]
    assert [r["trial"] for r in of(evs, "retry")] == [1]
    assert reservations(root, out["loop"])[f"{out['loop']}:t1:a2"]["amounts"]["trials"] == 0.0
    # trial 2: a bug is a failure: not retried, the study is told FAILED with the class as the reason
    assert [(f["trial"], f["failure_class"]) for f in of(evs, "trial_failed")] == [(2, "implementation_bug")]
    recs = tuned(evs)
    assert [(r.state, r.outcome_reason, r.value is None) for r in recs] == [
        ("complete", None, False),
        ("failed", "implementation_bug", True),
        ("complete", None, False),
    ]
    assert recs == study_records(root, evs)  # the study and the ledger say the same, once per trial
    assert len(of(evs, "tuning_trial")) == 3 and len({d["proposal"] for d in of(evs, "tuning_trial")}) == 3
    # the failed point still used the cap (3 trials, none free), and the next point was a NEW draw
    assert usage(root, "req-fail")["trials"] == 3.0 and out["final"]["reason"] == "trial_cap"
    assert len({json.dumps(p, sort_keys=True) for p in points(evs)}) == 3
    # the failed trial's workflow link is absent (it left no run), the others have one
    links = [d["workflow"] for d in of(evs, "tuning_trial")]
    assert links[1] is None and links[0]["workflow_id"] and links[2]["workflow_id"]
    # the dev values of the failed trial are not made up: no prediction digest, no value
    assert recs[1].prediction_digest is None and recs[1].split_digest is None


def test_a_cancelled_loop_leaves_its_trial_open_and_resumes_it_or_cancels_it_in_the_study(
    base: Path, tmp_path: Path
) -> None:
    # the operator's stop in the middle of trial 2: the run is interrupted (recorded), the loop pauses, and
    # the study trial stays RUNNING because the same trial resumes; nothing is told early
    root = project(base, tmp_path / "a", iforest=WEAK)
    trainer = Trainer(root, script={(2, 1): "stop"})
    out = search(root, "req-stop", DeterministicProposer(), trainer, profile="standard", max_trials=4)
    assert out["state"] == "stopped" and out["reason"] == "kill_switch" and out["exit_code"] == 75
    evs = events(root, out["loop"])
    interrupted = [r for r in of(evs, "trial_result") if r["trial"] == 2]
    assert len(interrupted) == 1 and interrupted[0]["interrupted"] and not interrupted[0]["ok"]
    assert len(of(evs, "tuning_trial")) == 1  # only trial 1 ended
    study = reopen(root, evs, "standard")
    try:
        running = study.outstanding()
        assert running is not None and running.number == 1
        stopped_point = dict(running.params)
        assert [r.state for r in study.trial_records()] == ["complete", "running"]
    finally:
        study.close()
    # cleared: the SAME point runs again as attempt 2 of the same trial; it is told once, as complete
    set_stop(root, "0")
    again = search(root, "req-stop", DeterministicProposer(), trainer, profile="standard", max_trials=4)
    assert again["loop"] == out["loop"] and again["state"] in ("frozen", "kept")
    t2 = [c for c in trainer.calls if c["trial"] == 2]
    assert [c["attempt"] for c in t2] == [1, 2]
    assert t2[1]["params"] == {k.rsplit(".", 1)[1]: v for k, v in stopped_point.items()}
    evs = events(root, out["loop"])
    assert [r.state for r in tuned(evs)] == ["complete"] * 4 and len(of(evs, "tuning_trial")) == 4
    assert tuned(evs) == study_records(root, evs, "standard")
    assert reservations(root, out["loop"])[f"{out['loop']}:t2:a2"]["amounts"]["trials"] == 0.0
    assert usage(root, "req-stop")["trials"] == 4.0

    # a stop followed by a change of a protected input: the loop is halted on resume, the open trial is
    # abandoned in the ledger and CANCELLED in the study, and every hold is settled or released
    root = project(base, tmp_path / "b", iforest=WEAK)
    trainer = Trainer(root, script={(2, 1): "stop"})
    out = search(root, "req-halt", DeterministicProposer(), trainer, profile="standard", max_trials=4)
    assert out["state"] == "stopped"
    set_stop(root, "0")
    contract = root / "contracts" / "cases" / "anomaly_demo" / "experiment.yaml"
    contract.write_text(contract.read_text() + "\n# edited while the loop was stopped\n")
    done = search(root, "req-halt", DeterministicProposer(), trainer, profile="standard", max_trials=4)
    assert done["state"] == "halted" and done["final"]["reason"] == "protected_changed"
    evs = events(root, out["loop"])
    assert [(f["trial"], f["failure_class"]) for f in of(evs, "trial_failed")] == [(2, "abandoned")]
    recs = tuned(evs)
    assert [(r.state, r.outcome_reason) for r in recs] == [("complete", None), ("cancelled", "abandoned")]
    assert recs == study_records(root, evs, "standard")
    held = reservations(root, out["loop"])
    assert not [k for k, r in held.items() if r["state"] == "reserved"]
    assert held[f"{out['loop']}:t2:a1"]["state"] == "committed"  # the run started: charged in full
    with Ledger(FactoryPaths(root).control_db) as led:
        assert led.request_state("req-halt")[0] == "Stopped" and not led.verify_chain()


class Crash(BaseException):
    """A simulated power loss: nothing in the loop catches a BaseException, so it ends the run where it is."""


@pytest.mark.parametrize(
    "where", ["experiment_after_ask", "experiment_after_point", "experiment_before_tell"]
)
def test_a_crash_at_any_step_of_a_trial_is_reconciled_on_resume_without_skipping_or_repeating_a_point(
    where: str, base: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ledger decides what happened. A point asked but never stored is re-issued unchanged by the study;
    a stored point replays; a trial decided in the ledger but not yet told to the study is told on resume.
    Whatever the crash, the final sequence, values and records equal an uninterrupted run's."""
    from mlops_factory.loops.experiment import controller

    clean = project(base, tmp_path / "clean", iforest=WEAK)
    ref = search(clean, "req-crash", DeterministicProposer(), Trainer(clean))
    ref_evs = events(clean, ref["loop"])

    root = project(base, tmp_path / "crash", iforest=WEAK)
    real = controller.crash_point
    fired: list[str] = []

    def crash_point(name: str) -> None:
        if (
            name == where
            and not fired
            and len(of(events(root, "exploop-req-crash-1"), "trial_admitted")) >= 2
        ):
            fired.append(name)  # the second trial, so a study trial was already told before
            raise Crash(name)
        real(name)

    monkeypatch.setattr(controller, "crash_point", crash_point)
    trainer = Trainer(root)
    with pytest.raises(Crash):
        search(root, "req-crash", DeterministicProposer(), trainer)
    monkeypatch.undo()
    assert fired == [where]
    mid = events(root, "exploop-req-crash-1")
    assert not [e for e in mid if e["to_state"] in ("frozen", "kept", "halted")]  # the loop is open

    out = search(root, "req-crash", DeterministicProposer(), trainer)
    assert out["loop"] == ref["loop"] and out["state"] == ref["state"]
    evs = events(root, out["loop"])
    assert points(evs) == points(ref_evs) and len(points(evs)) == 3
    assert [(r.state, r.value, r.params) for r in tuned(evs)] == [
        (r.state, r.value, r.params) for r in tuned(ref_evs)
    ]
    assert tuned(evs) == study_records(root, evs)
    assert len(of(evs, "tuning_trial")) == 3 and len({d["proposal"] for d in of(evs, "tuning_trial")}) == 3
    assert usage(root, "req-crash")["trials"] == 3.0
    with Ledger(FactoryPaths(root).control_db) as led:
        assert not led.verify_chain()


def test_a_damaged_study_database_halts_the_search_before_any_trial_and_is_never_repaired(
    base: Path, tmp_path: Path
) -> None:
    root = project(base, tmp_path, iforest=WEAK)
    db = FactoryPaths(root).factory / "tuning" / "anomaly_demo.db"
    db.parent.mkdir(parents=True, exist_ok=True)
    garbage = b"\x80\x04 this is a pickle stream, not an SQLite database"
    db.write_bytes(garbage)
    out = search(root, "req-bad-db", DeterministicProposer(), Trainer(root))
    assert out["state"] == "halted" and out["final"]["reason"] == "study_refused" and out["exit_code"] == 1
    assert out["final"]["code"] == "corrupt_db"
    evs = events(root, out["loop"])
    assert not of(evs, "trial_admitted")[1:] and not of(evs, "tuning_trial")
    assert [k for k in reservations(root, out["loop"]) if ":t" in k] == [f"{out['loop']}:t0:a1"]
    assert usage(root, "req-bad-db").get("trials", 0.0) == 0.0
    assert db.read_bytes() == garbage  # refused, not repaired or replaced
    with Ledger(FactoryPaths(root).control_db) as led:
        assert led.request_state("req-bad-db")[0] == "Stopped"


# -------------------- S2: Claude and deterministic searches compare


def _claude_range(ranges: dict[str, Any], params: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA,
        "case": "anomaly_demo",
        "model": "iforest",
        "observation": "aggregate dev metric of the incumbent",
        "change": "search the isolation forest",
        "mechanism": "more trees and a larger sample separate failures better",
        "scope": {"params": params or {}, "ranges": ranges},
        "expected": {"metric": "average_precision", "direction": "increase", "min_effect": 0.01},
        "refute_if": "the paired dev delta CI upper bound is below the predicted minimum effect",
    }


def test_claude_and_deterministic_searches_share_one_study_machinery(base: Path, tmp_path: Path) -> None:
    """Shows SHARED MACHINERY only, not that either path searches well: a Claude answer that names the same
    ranges as the deterministic proposer reaches the same study (same id, sampler, seed, space), so the same
    points, values and decisions, and the same stop rules. A narrower Claude range then gives another study
    whose points stay inside it. It says nothing about which proposer finds better parameters."""
    # the deterministic path: the whole tunable range
    d_root = project(base, tmp_path / "det", iforest=WEAK)
    det = search(d_root, "req-cmp", DeterministicProposer(), Trainer(d_root))
    det_evs = events(d_root, det["loop"])

    # the Claude path proposes exactly the same ranges (an answer through the real adapter and a scripted CLI)
    full = {p: {"low": lo, "high": hi} for p, (lo, hi) in BOUNDS.items()}
    c_root = project(base, tmp_path / "cl", iforest=WEAK)
    shim = testkit.fake_claude(
        tmp_path / "cl", [{"report": {"action": "propose", "hypothesis": _claude_range(full)}, "cost": 0.02}]
    )
    cl = search(c_root, "req-cmp", ClaudeProposer(shim), Trainer(c_root))
    cl_evs = events(c_root, cl["loop"])
    assert [p["source"] for p in of(cl_evs, "proposal")] == ["claude", "optuna", "optuna", "optuna"]
    # same study identity, same sampler, same seed, same space => the same points and the same decisions
    assert points(cl_evs) == points(det_evs) and len(points(det_evs)) == 3
    assert [r.tuning.study_id for r in tuned(cl_evs)] == [r.tuning.study_id for r in tuned(det_evs)]
    assert [r.value for r in tuned(cl_evs)] == [r.value for r in tuned(det_evs)]
    assert [d["outcome"] for d in of(cl_evs, "decision")] == [d["outcome"] for d in of(det_evs, "decision")]
    # the same stop rules: both ended at the cap, with the same budget accounting except Claude's cost
    assert cl["final"]["reason"] == det["final"]["reason"] == "trial_cap"
    assert usage(c_root, "req-cmp")["trials"] == usage(d_root, "req-cmp")["trials"] == 3.0
    assert usage(c_root, "req-cmp")["llm_usd_estimated"] == pytest.approx(0.02)
    assert usage(d_root, "req-cmp").get("llm_usd_estimated", 0.0) == 0.0
    assert of(cl_evs, "claude_started")[0]["prompt_version"] == proposers.PROMPT_VERSION_SEARCH
    prompt = testkit.calls(shim)[0]["prompt"]
    assert "train.alert_rate_cap" not in prompt and "never pick a point" in prompt
    products = pd.read_parquet(FactoryPaths(c_root).data / "splits" / "anomaly_demo" / "dev.parquet")[
        "Product ID"
    ]
    assert not any(str(i) in prompt for i in products)  # aggregates only: no product ids, no rows

    # a narrower range proposed by Claude: every point is inside it, fixed params are kept, another study
    n_root = project(base, tmp_path / "nar", iforest=WEAK)
    narrow = {
        "train.iforest.n_estimators": {"low": 300, "high": 600},
        "train.iforest.max_features": {"low": 0.6, "high": 0.9},
    }
    shim = testkit.fake_claude(
        tmp_path / "nar",
        [
            {
                "report": {
                    "action": "propose",
                    "hypothesis": _claude_range(narrow, {"train.iforest.max_samples": 512}),
                },
                "cost": 0.02,
            }
        ],
    )
    nr = search(n_root, "req-cmp", ClaudeProposer(shim), Trainer(n_root))
    n_evs = events(n_root, nr["loop"])
    pts = points(n_evs)
    assert len(pts) == 3 and sorted(pts[0]) == sorted(narrow)  # the study searches only what was named
    for p in pts:
        assert 300 <= p["train.iforest.n_estimators"] <= 600 and 0.6 <= p["train.iforest.max_features"] <= 0.9
    for t in of(n_evs, "trial_admitted")[1:]:
        assert t["params"]["train"]["iforest"]["max_samples"] == 512
    assert tuned(n_evs)[0].tuning.study_id != tuned(cl_evs)[0].tuning.study_id  # another space, another study
    assert of(n_evs, "range_admitted")[0]["ranges"] == narrow
    # the falsification condition is the loop's, unchanged: each trial's verdict is from the paired delta CI
    # against the predicted minimum effect of the proposal
    for d in of(n_evs, "decision"):
        assert (
            d["verdict"] in ("supported", "refuted", "inconclusive")
            and d["delta"]["low"] <= d["delta"]["high"]
        )
        assert d["claim_contradicted"] == (d["verdict"] == "refuted")


def test_claude_ranges_outside_tunables_are_refused_and_no_trial_is_reserved(
    base: Path, tmp_path: Path
) -> None:
    root = project(base, tmp_path)
    bad = _claude_range({"train.iforest.n_estimators": {"low": 5, "high": 99999}})
    owned = _claude_range({"train.alert_rate_cap": {"low": 0.1, "high": 0.9}})
    shim = testkit.fake_claude(
        tmp_path,
        [
            {"report": {"action": "propose", "hypothesis": bad}, "cost": 0.02},
            {"report": {"action": "propose", "hypothesis": owned}, "cost": 0.02},
            {"report": STOP, "cost": 0.02},
        ],
    )
    out = search(root, "req-cl-bad", ClaudeProposer(shim), Trainer(root))
    assert (
        out["state"] == "kept" and out["final"]["reason"] == "proposer_done" and out["refused_proposals"] == 2
    )
    evs = events(root, out["loop"])
    refused = [{r["code"] for r in e["refusals"]} for e in of(evs, "proposal_refused")]
    assert refused[0] == {"out_of_range"} and "human_owned" in refused[1]
    keys = sorted(reservations(root, out["loop"]))
    assert [k for k in keys if ":t" in k] == [
        f"{out['loop']}:t0:a1"
    ]  # only the incumbent's run; the rest is calls
    assert len([k for k in keys if ":c" in k]) == 6  # three Claude calls, each a request and a session hold
    assert usage(root, "req-cl-bad").get("trials", 0.0) == 0.0 and not of(evs, "tuning_trial")


# -------------------- S3: one frozen candidate, no acceptance


def _admit(led: Ledger, candidate: str, request: str, case: str = "anomaly_demo") -> Any:
    return Intake(led).admit(
        candidate=candidate,
        evaluation_contract="sha256:" + "c" * 64,
        case=case,
        request_id=request,
        holdout="sha256:" + "h" * 64,
        baseline=None,
        evaluator="sha256:" + "e" * 64,
        inputs={"note": "n02 test"},
        actor="n02-test",
    )


def test_the_search_ends_at_one_frozen_candidate_and_the_acceptance_rules_still_hold(
    base: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = project(base, tmp_path, iforest=WEAK)
    paths = FactoryPaths(root)
    assert (paths.factory / "operator" / "acceptance" / "anomaly_demo" / "acceptance.parquet").is_file()
    read: list[str] = []
    real = pd.read_parquet

    def spy(path: Any, *a: Any, **k: Any) -> Any:
        read.append(str(path))
        return real(path, *a, **k)

    monkeypatch.setattr(pd, "read_parquet", spy)
    out = search(root, "req-s3", DeterministicProposer(), Trainer(root))
    monkeypatch.undo()
    assert out["state"] == "frozen" and out["exit_code"] == 0
    evs = events(root, out["loop"])
    assert len(of(evs, "tuning_trial")) == 3 and out["incumbent_trial"] in (1, 2, 3)

    # exactly one candidate spec is frozen: the loop's adopted incumbent, with its search provenance
    frozen_files = sorted((paths.factory / "experiments").glob("*/frozen.json"))
    assert [p.parent.name for p in frozen_files] == [out["loop"]]
    assert digest_file(frozen_files[0]) == out["final"]["frozen_digest"]
    doc = json.loads(frozen_files[0].read_text())
    assert doc["trial"] == out["incumbent_trial"] and doc["schema_version"] == "factory.experiment.frozen/v1"
    s = doc["search"]
    assert (
        s["trials_searched"] == 3
        and s["sampler"] == "tpe"
        and s["dev_value_is_optimistic_after_selection"] is True
    )
    assert s["trial_number"] == doc["trial"] - 1 and "not an acceptance result" in s["note"]
    chosen = next(r for r in tuned(evs) if r.tuning.trial_number == s["trial_number"])
    assert doc["params"]["train"]["iforest"] == {k.rsplit(".", 1)[1]: v for k, v in chosen.params.items()}
    # the loop never evaluated acceptance data: no acceptance file was read, no intake row, no evaluation
    # event, and the request is Frozen (waiting for a human-requested evaluation), not Evaluating
    inside = [os.path.relpath(p, root) for p in read if str(p).startswith(str(root))]
    assert inside and not [p for p in inside if "acceptance" in p or "operator" in p]
    with Ledger(paths.control_db) as led:
        assert Intake(led).records() == []
        assert led.conn.execute("SELECT count(*) FROM events WHERE entity='evaluation'").fetchone()[0] == 0
        assert led.request_state("req-s3")[0] == "Frozen"
    assert doc["acceptance_slots"]["request_used"] == 0 and doc["acceptance_slots"]["request_cap"] == 2
    assert not (paths.factory / "reports" / "evaluation").exists()
    # the study never saw the acceptance split: every digest it recorded is the dev split's
    dev_digest = digest_file(paths.data / "splits" / "anomaly_demo" / "dev.parquet")
    assert {r.split_digest for r in tuned(evs)} == {dev_digest}

    # the acceptance rules are unchanged for the best trial: one candidate once, two per request
    frozen = out["final"]["frozen_digest"]
    with Ledger(paths.control_db) as led:
        first = _admit(led, frozen, "req-s3")
        assert first.created and first.record.request_seq == 1
        again = _admit(led, frozen, "req-s3")  # the same candidate under the same contract: no new slot
        assert not again.created and again.record.request_seq == 1
        second = _admit(led, "sha256:" + "2" * 64, "req-s3")
        assert second.created and second.record.request_seq == 2
        with pytest.raises(EvaluationRefused) as exc:
            _admit(led, "sha256:" + "3" * 64, "req-s3")
        assert exc.value.reason == "request_limit"
        assert Intake(led).request_count("req-s3") == 2

    # a loop for a request that already used both slots does not search at all: halted before any trial
    root2 = project(base, tmp_path / "full", iforest=WEAK)
    with Ledger(FactoryPaths(root2).control_db) as led:
        _admit(led, "sha256:" + "4" * 64, "req-full")
        _admit(led, "sha256:" + "5" * 64, "req-full")
    full = search(root2, "req-full", DeterministicProposer(), Trainer(root2))
    assert full["state"] == "halted" and full["final"]["reason"] == "acceptance_cap"
    evs2 = events(root2, full["loop"])
    assert not of(evs2, "trial_admitted") and not of(evs2, "range_admitted") and not of(evs2, "tuning_trial")
    assert not list((FactoryPaths(root2).factory / "experiments").glob("*/frozen.json"))


def test_a_search_that_finds_nothing_better_keeps_the_incumbent_and_freezes_nothing(
    base: Path, tmp_path: Path
) -> None:
    root = project(base, tmp_path)
    out = search(root, "req-keep", DeterministicProposer(), Trainer(root, flat=True), profile="standard")
    assert (
        out["state"] == "kept" and out["incumbent_trial"] == 0 and out["final"]["outcome"] == "incumbent_kept"
    )
    assert not list((FactoryPaths(root).factory / "experiments").glob("*/frozen.json"))
    with Ledger(FactoryPaths(root).control_db) as led:
        assert Intake(led).records() == [] and led.request_state("req-keep")[0] == "Stopped"


# -------------------- the `tune` commands


def _cli(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST", "FACTORY_CRASH_AT"))}
    env.update(FACTORY_PROJECT_ROOT=str(root), FACTORY_NO_NETWORK="1")
    return subprocess.run(
        [sys.executable, "-m", "mlops_factory.tuning.cli", *args],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )


def test_the_tune_commands_report_the_search_from_the_ledger(base: Path, tmp_path: Path) -> None:
    root = project(base, tmp_path, iforest=WEAK)
    out = search(root, "req-cli", DeterministicProposer(), Trainer(root))
    status = _cli(root, "status", "--request", "req-cli")
    assert status.returncode == 0, status.stderr
    doc = json.loads(status.stdout)
    assert doc["loop"] == out["loop"] and len(doc["search"]["trials"]) == 3
    assert doc["study_db"] == {"path": ".factory/tuning/anomaly_demo.db", "exists": True, "pickle_free": True}
    rows = [json.loads(line) for line in _cli(root, "records", "--request", "req-cli").stdout.splitlines()]
    assert [r["record"]["state"] for r in rows] == ["complete"] * 3
    assert [TrialRecord.model_validate(r["record"]).params for r in rows] == points(events(root, out["loop"]))
    assert _cli(root, "status", "--request", "req-none").returncode == 1
    # a start the loop refuses is the loop's refusal (64), before any budget: a case without a dev comparison
    refused = _cli(root, "run", "fraud_demo", "--request", "req-fraud")
    assert refused.returncode == 64 and json.loads(refused.stdout)["reason"] == "case_not_supported"
    assert _cli(root, "run", "anomaly_demo", "--request", "r", "--profile", "huge").returncode != 0
    help_ = _cli(root, "--help")
    assert help_.returncode == 0 and "run" in help_.stdout and "records" in help_.stdout


# -------------------- one trial = one pipeline workflow (real)


@pytest.mark.slow
def test_a_trial_is_one_real_pipeline_workflow_run_in_the_loops_workspace(tmp_path: Path) -> None:
    root = ta.make_project(tmp_path, n=ROWS)
    _policy(root)
    p = case_params("anomaly_demo")
    p["train"]["iforest"] = dict(WEAK)
    render(root, "anomaly_demo", p)
    out = search(
        root, "req-real", DeterministicProposer(), None, profile="lite", max_trials=2, trials_per_range=2
    )
    assert out["final"]["reason"] == "trial_cap" and [t["trial"] for t in out["trials"]] == [0, 1, 2]
    evs = events(root, out["loop"])
    results = {r["trial"]: r for r in of(evs, "trial_result") if r["ok"]}
    ids = []
    for n in (0, 1, 2):
        pipe = results[n]["outputs"]["pipeline"]
        assert pipe["engine"] == "temporal" and pipe["workflow_id"].startswith("pipeline-")
        assert {"train", "predict_dev"} <= set(results[n]["ran"])  # the changed params re-ran the stages
        ids.append(pipe["workflow_id"])
    assert len(set(ids)) == 3  # a distinct params digest is a distinct workflow
    recs = tuned(evs)
    assert [r.state for r in recs] == ["complete", "complete"]
    for r, n in zip(recs, (1, 2), strict=True):
        assert r.value == pytest.approx(independent_ap(root, results[n]["outputs"]), rel=1e-9)
        assert (
            r.params["train.iforest.n_estimators"]
            == (of(evs, "trial_admitted")[n]["params"]["train"]["iforest"]["n_estimators"])
        )
    assert [d["workflow"]["workflow_id"] for d in of(evs, "tuning_trial")] == ids[1:]
    assert all(d["workflow_problems"] == [] for d in of(evs, "tuning_trial"))
    ws = workspace.loop_dir(FactoryPaths(root), out["loop"]) / "workspace"
    assert (ws / ".factory" / "temporal").is_dir() and not (ws / ".dvc").exists()
    rendered = yaml.safe_load((ws / "pipelines" / "anomaly_demo" / "params.yaml").read_text())["train"][
        "iforest"
    ]
    assert rendered == of(evs, "trial_admitted")[2]["params"]["train"]["iforest"]  # the last trial's point
    assert pickle_free(FactoryPaths(root).factory / "tuning" / "anomaly_demo.db")


# -------------------- review follow-ups: contract edits, profile, fixed lists, caps, forecast, digests


def _edit_v2_seeds(root: Path) -> None:
    f = root / "contracts" / "cases" / "anomaly_demo" / "experiment.v2.yaml"
    doc = yaml.safe_load(f.read_text())
    doc["seeds"] = [*doc["seeds"], 7]
    f.write_text(yaml.safe_dump(doc, allow_unicode=True))


def _study_count(root: Path) -> int:
    import sqlite3

    con = sqlite3.connect(FactoryPaths(root).factory / "tuning" / "anomaly_demo.db")
    try:
        return int(con.execute("SELECT count(*) FROM studies").fetchone()[0])
    finally:
        con.close()


def test_a_v2_contract_edit_while_stopped_settles_the_recorded_study_and_opens_no_new_one(
    base: Path, tmp_path: Path
) -> None:
    root = project(base, tmp_path, iforest=WEAK)
    trainer = Trainer(root, script={(2, 1): "stop"})
    out = search(root, "req-v2", DeterministicProposer(), trainer, profile="standard", max_trials=4)
    assert out["state"] == "stopped"
    evs = events(root, out["loop"])
    study_id = next(r["tuning"]["study_id"] for r in of(evs, "proposal") if isinstance(r.get("tuning"), dict))
    assert _study_count(root) == 1
    paths = FactoryPaths(root)
    assert settle_orphan_trial(paths, "anomaly_demo", study_id, 1).state == "running"  # type: ignore[union-attr]
    set_stop(root, "0")
    _edit_v2_seeds(root)  # a semantic edit: the experiment digest, hence the study's name, changes
    done = search(root, "req-v2", DeterministicProposer(), trainer, profile="standard", max_trials=4)
    assert done["state"] == "halted" and done["final"]["reason"] == "protected_changed"
    assert "experiment_contract_v2" in done["final"]["changed"]
    evs = events(root, out["loop"])
    assert [(f["trial"], f["failure_class"]) for f in of(evs, "trial_failed")] == [(2, "abandoned")]
    # the old study's trial is settled by its recorded id: cancelled / abandoned, never RUNNING for ever
    old = settle_orphan_trial(paths, "anomaly_demo", study_id, 1)
    assert old is not None and (old.state, old.outcome_reason) == ("cancelled", "abandoned")
    ended = [d for d in of(evs, "tuning_trial") if d["proposal"] == 2]
    assert len(ended) == 1 and ended[0]["orphan_study"] is True
    assert (ended[0]["record"]["state"], ended[0]["record"]["outcome_reason"]) == ("cancelled", "abandoned")
    assert ended[0]["record"]["tuning"]["study_id"] == study_id
    assert _study_count(root) == 1  # no empty study was opened under the edited contract
    assert not of(evs, "tuning_sync_failed")
    assert not [k for k, r in reservations(root, out["loop"]).items() if r["state"] == "reserved"]


def test_a_study_trial_that_is_missing_is_an_explicit_event_never_a_silent_skip(
    base: Path, tmp_path: Path
) -> None:
    root = project(base, tmp_path, iforest=WEAK)
    trainer = Trainer(root, script={(2, 1): "stop"})
    out = search(root, "req-miss", DeterministicProposer(), trainer, profile="standard", max_trials=3)
    assert out["state"] == "stopped"
    set_stop(root, "0")
    (FactoryPaths(root).factory / "tuning" / "anomaly_demo.db").unlink()  # the working store is lost
    done = search(root, "req-miss", DeterministicProposer(), trainer, profile="standard", max_trials=3)
    evs = events(root, out["loop"])
    failed = of(evs, "tuning_sync_failed")
    assert failed and {f["reason"] for f in failed} == {"study_trial_missing"}
    assert {f["proposal"] for f in failed} == {2}  # the open trial's draw (trial 1 was already recorded)
    assert len({f["proposal"] for f in failed}) == len(failed)
    assert done["state"] != "step_error" and done.get("final", {}).get("reason") != "step_error"


def test_a_resumed_loop_keeps_the_profile_it_was_created_under(base: Path, tmp_path: Path) -> None:
    root = project(base, tmp_path, iforest=WEAK)
    trainer = Trainer(root, script={(2, 1): "stop"})
    out = search(root, "req-prof", DeterministicProposer(), trainer, profile="lite")
    assert out["state"] == "stopped" and out["budget"]["limits"]["trials"] == 3.0
    set_stop(root, "0")
    again = search(root, "req-prof", DeterministicProposer(), trainer, profile="extended")
    assert again["loop"] == out["loop"] and again["final"]["reason"] == "trial_cap"
    assert again["budget"]["limits"]["trials"] == 3.0  # lite's cap, not extended's 12
    t2 = [c for c in trainer.calls if c["trial"] == 2]
    assert [c["rss_limit"] for c in t2] == [2 * GIB, 2 * GIB]  # not extended's 10 GiB
    assert len(tuned(events(root, out["loop"]))) == 3
    assert events(root, out["loop"])[0]["detail"]["profile"] == "lite"


def test_a_fixed_list_of_range_hypotheses_is_not_consumed_by_the_points_the_study_drew(
    base: Path, tmp_path: Path
) -> None:
    root = project(base, tmp_path, iforest=WEAK)
    first = _claude_range(
        {"train.iforest.n_estimators": {"low": 300, "high": 600}},
        {"train.iforest.max_samples": 512, "train.iforest.max_features": 1.0},
    )
    second = _claude_range({"train.iforest.n_estimators": {"low": 700, "high": 900}})
    out = search(
        root,
        "req-list",
        DeterministicProposer([first, second, STOP]),
        Trainer(root),
        profile="standard",
        trials_per_range=2,
        max_trials=4,
    )
    evs = events(root, out["loop"])
    assert [d["ranges"] for d in of(evs, "range_admitted")] == [
        first["scope"]["ranges"],
        second["scope"]["ranges"],
    ]
    props = of(evs, "proposal")
    assert [p["source"] for p in props] == [
        "deterministic",
        "optuna",
        "optuna",
        "deterministic",
        "optuna",
        "optuna",
    ]
    assert [sorted(p) for p in points(evs)] == [["train.iforest.n_estimators"]] * 4
    pts = [p["train.iforest.n_estimators"] for p in points(evs)]
    assert all(300 <= v <= 600 for v in pts[:2]) and all(
        700 <= v <= 900 for v in pts[2:]
    )  # each range, its own
    assert [r["proposal"] for r in of(evs, "range_closed")][:1] == [
        0
    ]  # the first range closed after 2 points
    assert len(of(evs, "tuning_trial")) == 4 and out["final"]["reason"] in ("trial_cap", "stagnation")


def test_refused_draws_and_the_study_cap_are_reported_for_what_they_are(base: Path, tmp_path: Path) -> None:
    # (a) a range that is exactly the incumbent's values: every draw is `no_change`, refused, none runs
    root = project(base, tmp_path / "a", iforest=WEAK)
    pinned = _claude_range(
        {
            p: {"low": v, "high": v}
            for p, v in (
                ("train.iforest.n_estimators", WEAK["n_estimators"]),
                ("train.iforest.max_samples", WEAK["max_samples"]),
                ("train.iforest.max_features", WEAK["max_features"]),
            )
        }
    )
    trainer = Trainer(root)
    out = search(root, "req-pin", DeterministicProposer([pinned]), trainer)
    assert out["final"]["reason"] == "proposals_refused" and out["state"] == "kept"
    evs = events(root, out["loop"])
    assert [[r["code"] for r in e["refusals"]] for e in of(evs, "proposal_refused")] == [["no_change"]] * 3
    assert [t["trial"] for t in out["trials"]] == [0] and usage(root, "req-pin").get("trials", 0.0) == 0.0
    assert [(r.state, r.outcome_reason) for r in tuned(evs)] == [("failed", "refused_no_change")] * 3
    assert tuned(evs) == study_records(root, evs)  # the study says the same: failed, not running
    assert [c["trial"] for c in trainer.calls] == [0]

    # (b) a one-point range drawn again and again: the point runs once, later draws are `already_tested`.
    # The study's cap (lite 3) counts every draw, so it is reached with ONE trial run: reported as
    # `study_cap` with the true counts, never as `trial_cap` (the request's own cap of 3 trials is far)
    root = project(base, tmp_path / "b", iforest=WEAK)
    one = _claude_range({"train.iforest.n_estimators": {"low": 50, "high": 50}})
    out = search(root, "req-one", DeterministicProposer([one, one, STOP]), Trainer(root), trials_per_range=2)
    assert out["final"]["reason"] == "study_cap"
    assert out["final"]["stop_rule"] == {"trials_run": 1, "study_draws": 3, "refused_draws": 2, "limit": 3.0}
    evs = events(root, out["loop"])
    assert [r.state for r in tuned(evs)] == ["complete", "failed", "failed"]
    assert {r.outcome_reason for r in tuned(evs)[1:]} == {"refused_already_tested"}
    assert usage(root, "req-one")["trials"] == 1.0


def test_a_search_loop_refuses_a_request_id_that_names_acceptance_data(base: Path, tmp_path: Path) -> None:
    """The loop's prediction paths carry the request id, and the dev-only objective refuses any path that
    names acceptance data: such an id would fail every trial as `acceptance_access`. Refused at the start."""
    for rid in ("req-holdout-check", "acceptance-run"):
        root = project(base, tmp_path / rid, iforest=WEAK)
        out = search(root, rid, DeterministicProposer(), Trainer(root))
        assert out["state"] == "refused" and out["reason"] == "request_id" and out["exit_code"] == 64
        with Ledger(FactoryPaths(root).control_db) as led:
            assert not led.conn.execute("SELECT 1 FROM reservations").fetchall()


def test_the_acceptance_digests_the_objective_refuses_are_the_split_manifests_acceptance_files(
    base: Path,
) -> None:
    from mlops_factory.loops.experiment import searching

    paths = FactoryPaths(base)
    want = digest_file(paths.factory / "operator" / "acceptance" / "anomaly_demo" / "acceptance.parquet")
    man = json.loads((paths.data / "manifests" / "anomaly_demo-split.manifest.json").read_text())
    listed = [f["digest"] for f in man["files"] if f["path"].startswith("operator/")]
    assert listed == [want] and want.startswith("sha256:")
    assert searching.acceptance_digests(base, ["ai4i2020", "anomaly_demo-split"]) == [
        want
    ]  # the raw asset adds none
    assert searching.acceptance_digests(base, ["no-such-asset"]) == []
    train, dev = (
        digest_file(paths.data / "splits" / "anomaly_demo" / f"{n}.parquet") for n in ("train", "dev")
    )
    assert want not in (train, dev)


class ForecastTrainer:
    """The stand-in trial for forecast (MAE, minimise): predictions are the target plus noise that shrinks
    with the number of boosting iterations, written for the evaluable dev hours the evaluator scores."""

    def __init__(self, root: Path) -> None:
        dev = pd.read_parquet(FactoryPaths(root).data / "splits" / "forecast_demo" / "dev.parquet")
        dev = dev.loc[~dev["target_missing"].astype(bool)]
        self.ids = dev["row_id"].astype(str).to_numpy()
        self.y = dev["cnt"].to_numpy(float)
        self.calls: list[dict[str, Any]] = []

    def __call__(self, ws: Path, case: str, **kw: Any) -> workspace.TrialRun:
        log: Path = kw["log"]
        params = yaml.safe_load((ws / "pipelines" / case / "params.yaml").read_text())
        self.calls.append(dict(params["train"]["hgb"]))
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("stand-in trial\n")
        kw["on_start"](os.getpid(), psutil.Process().create_time())
        sigma = 60.0 / (1.0 + math.log(params["train"]["hgb"]["max_iter"]))
        pred = self.y + np.random.default_rng(int(digest_json(params)[7:15], 16)).normal(
            0, sigma, len(self.y)
        )
        w = FactoryPaths(ws).work / case
        (w / "predictions" / "hgb").mkdir(parents=True, exist_ok=True)
        (w / "model" / "hgb").mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"row_id": self.ids, "prediction": pred}).to_parquet(
            w / "predictions" / "hgb" / "dev.parquet"
        )
        key = digest_json(params)
        (w / "model" / "hgb" / "train.json").write_text(
            json.dumps({"mlflow_run_id": "stand-in", "trial_key": key})
        )
        (w / "trial-run.json").write_text(
            json.dumps(
                {"workflow_id": "pipeline-" + key[7:23], "ran": ["train"], "stage_cache_keys": {"train": key}}
            )
        )
        return workspace.TrialRun(0, 0.2, 0.2, ran=["train"])


def test_a_forecast_search_minimises_mae_through_the_same_study(tmp_path: Path) -> None:
    from mlops_factory.testing import forecast_demo as tf

    root = tf.make_project(tmp_path)
    _policy(root)
    p = case_params("forecast_demo")
    p["train"]["hgb"].update(max_iter=5)  # a weak incumbent: more iterations lower the stand-in's error
    for f in ("assets", "features", "lagged_inputs"):
        p[f] = yaml.safe_load((root / "pipelines" / "forecast_demo" / "params.yaml").read_text())[f]
    render(root, "forecast_demo", p)
    trainer = ForecastTrainer(root)
    out = search(root, "req-fc", DeterministicProposer(), trainer, case="forecast_demo")
    assert out["final"]["reason"] == "trial_cap" and [t["trial"] for t in out["trials"]] == [0, 1, 2, 3]
    evs = events(root, out["loop"])
    recs = tuned(evs)
    assert len(recs) == 3 and all(r.state == "complete" for r in recs)
    assert {r.tuning.direction for r in recs} == {"minimize"}
    # the value is MAE recomputed here from the stored predictions and the project's dev targets
    dev = pd.read_parquet(FactoryPaths(root).data / "splits" / "forecast_demo" / "dev.parquet")
    truth = dev.loc[~dev["target_missing"].astype(bool)].assign(row_id=lambda d: d["row_id"].astype(str))
    results = {r["trial"]: r for r in of(evs, "trial_result") if r["ok"]}
    for r, n in zip(recs, (1, 2, 3), strict=True):
        stored = results[n]["outputs"]["predictions"]
        pred = pd.read_parquet(FactoryPaths(root).factory / stored["ref"]).assign(
            row_id=lambda d: d["row_id"].astype(str)
        )
        joined = truth.merge(pred, on="row_id", validate="one_to_one")
        assert r.value == pytest.approx(
            float(np.mean(np.abs(joined["prediction"] - joined["cnt"]))), rel=1e-9
        )
    # points are inside the hgb TUNABLES (including the loss choice) and the loop adopted by LOWER error
    for pt in points(evs):
        assert sorted(pt) == sorted(t.path for t in scope.TUNABLES["forecast_demo"])
        for path, v in pt.items():
            assert scope.tunables("forecast_demo")[path].problem(v) is None
    decisions = of(evs, "decision")
    assert any(d["outcome"] == "adopted" for d in decisions)
    for d in decisions:
        if d["outcome"] == "adopted":
            assert (
                d["metric"]["value"] < d["incumbent_metric"]["value"] and d["delta"]["value"] > 0
            )  # oriented
    assert out["state"] == "frozen" and out["exit_code"] == 0
    assert tuned(evs) == study_records_for(root, evs, "forecast_demo")


def study_records_for(root: Path, evs: list[dict[str, Any]], case: str) -> list[TrialRecord]:
    admitted = of(evs, "range_admitted")[-1]
    exp = load_document(root / "contracts" / "cases" / case / "experiment.v2.yaml")
    ev = load_document(root / "contracts" / "cases" / case / "evaluation.yaml")
    data = load_document(root / "contracts" / "cases" / case / "data.yaml")
    assert isinstance(exp, ExperimentContractV2)
    assert isinstance(ev, EvaluationContract) and isinstance(data, DataContract)
    space = build_space(
        case,
        admitted["model"],
        exp,
        forbidden_columns=data.forbidden_features,
        narrowing=admitted["ranges"],
        paths=list(admitted["ranges"]),
    )
    study = TuningStudy.open(
        FactoryPaths(root),
        experiment=exp,
        evaluation=ev,
        data=data,
        space=space,
        profile="lite",
        request_id=events_request(evs),
    )
    try:
        return study.trial_records()
    finally:
        study.close()
