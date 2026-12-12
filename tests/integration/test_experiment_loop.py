"""L01 acceptance: the bounded inner experiment loop (docs/dev/adr/0051-experiment-loop.md).

Projects are temporary: the anomaly fixture project (`testing.anomaly.make_project`, 4000 synthetic
readings so that dev has >= 50 failures, the contract's `min_samples`) and a private copy of the
session's trained forecast project (`testing.m3.shared_trained` + `copy_project`). Each gets a copy
of the repository's policy files. The repository's own pipelines, params, pipeline definition and `.factory`
are never touched; each test also checks that the loop leaves its project's own params, pipeline.yaml and
work area unchanged (trials run in the loop's workspace). Trials are real pipeline workflow runs (Temporal);
Claude is the scripted fake CLI (`loops.scripted_claude`) through the H02 adapter. Fixture numbers are
structure checks, never performance evidence. Nothing here prints rows, labels or prompts.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil
import pytest
import yaml
from pydantic import ValidationError
from sklearn.metrics import average_precision_score

from mlops_factory.canonical import digest_file
from mlops_factory.cases import case_module
from mlops_factory.contracts.contracts import DataContract, EvaluationContract, ExperimentContract
from mlops_factory.contracts.registry import load_document
from mlops_factory.control.budget import STOP_FLAG, Budget
from mlops_factory.control.ledger import Ledger
from mlops_factory.loops.experiment import memory, scope, store, workspace
from mlops_factory.loops.experiment.controller import TEST_HOOKS_ENV, ExperimentConfig, ExperimentLoop, clean
from mlops_factory.loops.experiment.hypothesis import SCHEMA, ExperimentHypothesis, verdict
from mlops_factory.loops.experiment.proposers import ClaudeProposer, DeterministicProposer
from mlops_factory.paths import FactoryPaths
from mlops_factory.pipelines.runner import case_params, render
from mlops_factory.testing import anomaly_demo as ta
from mlops_factory.testing import m3
from mlops_factory.testing.kits import loops as testkit
from mlops_factory.tracking.mlflow_adapter import TAG_TRIAL, MlflowTracking

REPO = Path(__file__).resolve().parents[2]
ALL_CASES = ("anomaly_demo", "fraud_demo", "forecast_demo", "recommendation_demo", "vision_demo", "nlp_demo")
ANOMALY_ROWS = 4000
WEAK_FOREST = {"n_estimators": 10, "max_samples": 16, "max_features": 0.1}
STOP = {"action": "stop", "reason": "nothing more worth a trial"}

pytestmark = [pytest.mark.timeout(600)]


# ----------------------------------------------------------------------------- helpers


def _policy(root: Path) -> None:
    (root / "contracts" / "policy").mkdir(parents=True, exist_ok=True)
    for name in ("budgets.yaml", "operations.yaml"):
        shutil.copy(REPO / "contracts" / "policy" / name, root / "contracts" / "policy" / name)


def _code_copy(root: Path) -> Path:
    """A private copy of the package next to the project, for the `code_root` test hook (the tests
    that change "the live code" change this copy, never the repository's src/)."""
    dst = root.parent / "code" / "mlops_factory"
    if not dst.exists():
        shutil.copytree(workspace.package_root(), dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    return dst


def anomaly_project(base: Path, iforest: dict[str, Any] | None = None, *, seed_outputs: bool = False) -> Path:
    root = ta.make_project(base, n=ANOMALY_ROWS)
    _policy(root)
    if iforest is not None:
        p = case_params("anomaly_demo")
        p["train"]["iforest"] = dict(iforest)
        render(root, "anomaly_demo", p)
    if seed_outputs:  # the project's own pipeline outputs exist, so "never written" is checkable
        ta.stage_inputs(root)
    return root


def forecast_project(tmp_path_factory: Any, base: Path, max_iter: int) -> Path:
    t = m3.copy_project(m3.shared_trained(tmp_path_factory, "forecast_demo"), base)
    _policy(t.root)
    p = yaml.safe_load((t.root / "pipelines" / "forecast_demo" / "params.yaml").read_text())
    p["train"]["hgb"]["max_iter"] = max_iter
    render(t.root, "forecast_demo", p)
    assert any((FactoryPaths(t.root).work / "forecast_demo").rglob("*.parquet"))  # trained in-process
    return t.root


def hyp(
    case: str, params: dict[str, Any], *, change: str = "tune", paths: tuple[str, ...] = (), **kw: Any
) -> dict[str, Any]:
    metric, direction, model, effect = {
        "anomaly_demo": ("average_precision", "increase", "iforest", 0.02),
        "forecast_demo": ("mae", "decrease", "hgb", 1.0),
    }[case]
    return {
        "schema_version": SCHEMA,
        "case": case,
        "model": kw.get("model", model),
        "observation": "aggregate dev metric of the incumbent",
        "change": change,
        "mechanism": "capacity of the model family",
        "scope": {"params": params, "paths": list(paths)},
        "expected": {
            "metric": kw.get("metric", metric),
            "direction": kw.get("direction", direction),
            "min_effect": kw.get("min_effect", effect),
        },
        "refute_if": "the paired dev delta CI upper bound is below the predicted minimum effect",
    }


def run_loop(root: Path, case: str, request: str, proposer: Any, **kw: Any) -> dict[str, Any]:
    runner = kw.pop("runner", None)
    cfg = ExperimentConfig(case=case, request=request, **{"profile": "standard", **kw})
    return ExperimentLoop(root, cfg, proposer, runner=runner).run()


def events(root: Path, loop: str | None = None) -> list[dict[str, Any]]:
    with Ledger(FactoryPaths(root).control_db) as led:
        return store.events(led, loop)


def of(evs: list[dict[str, Any]], kind: str) -> list[dict[str, Any]]:
    return [e["detail"] for e in evs if e["kind"] == kind]


def project_state(root: Path, case: str) -> dict[str, Any]:
    """Digests of the project's own params, pipeline definition and work area, and whether it ever got a
    Temporal server of its own (the loop must never change or create any of them: trials run in the
    loop's workspace)."""
    paths = FactoryPaths(root)
    work = paths.work / case
    definition = root / "pipelines" / case / "pipeline.yaml"
    files = sorted((p.relative_to(work).as_posix(), digest_file(p)) for p in work.rglob("*") if p.is_file())
    assert definition.is_file() and files, "seed the project's own outputs first"
    return {
        "params": digest_file(root / "pipelines" / case / "params.yaml"),
        "pipeline": digest_file(definition),
        "work": files,
        "temporal": (paths.factory / "temporal").exists(),
    }


def contracts(case: str, root: Path = REPO) -> tuple[ExperimentContract, EvaluationContract, DataContract]:
    base = root / "contracts" / "cases" / case
    exp = load_document(base / "experiment.yaml", expect=ExperimentContract)
    ev = load_document(base / "evaluation.yaml", expect=EvaluationContract)
    data = load_document(base / "data.yaml", expect=DataContract)
    assert isinstance(exp, ExperimentContract) and isinstance(ev, EvaluationContract)
    assert isinstance(data, DataContract)
    return exp, ev, data


def scope_ctx(case: str) -> scope.ScopeContext:
    exp, ev, data = contracts(case)
    return scope.ScopeContext(case, exp, ev, data, dict(case_module(case).MODELS), case_params(case))


def codes(h: dict[str, Any], ctx: scope.ScopeContext) -> list[str]:
    return [r.code for r in scope.check(ExperimentHypothesis.model_validate(h), ctx)]


def reservation(led: Ledger, key: str) -> dict[str, Any]:
    r = led.conn.execute("SELECT * FROM reservations WHERE idempotency_key=?", (key,)).fetchone()
    assert r is not None, key
    return {"state": r["state"], "amounts": json.loads(r["amounts_json"])}


def independent_arrays(
    root: Path, case: str, evs: list[dict[str, Any]]
) -> tuple[np.ndarray, np.ndarray | None, dict[int, np.ndarray]]:
    """Dev labels/targets (and days for forecast) from the project's split and every stored trial
    output aligned with them, read here with pandas (not with the loop's comparison code)."""
    paths = FactoryPaths(root)
    dev = pd.read_parquet(paths.data / "splits" / case / "dev.parquet")
    dev["row_id"] = dev["row_id"].astype(str)
    if case == "anomaly_demo":
        dev = dev.sort_values("row_id")
        y, blocks, col = dev["Machine failure"].to_numpy(dtype=float), None, "score"
    else:
        dev = dev.loc[~dev["target_missing"].astype(bool)].sort_values("row_id")
        y, col = dev["cnt"].to_numpy(dtype=float), "prediction"
        blocks = pd.to_datetime(dev["ts"]).dt.strftime("%Y-%m-%d").to_numpy()
    preds: dict[int, np.ndarray] = {}
    for r in of(evs, "trial_result"):
        if not r["ok"]:
            continue
        stored = r["outputs"]["predictions"]
        file = paths.factory / stored["ref"]
        assert digest_file(file) == stored["digest"]
        pred = pd.read_parquet(file)
        pred["row_id"] = pred["row_id"].astype(str)
        aligned = dev[["row_id"]].merge(pred, on="row_id", how="left", validate="one_to_one")
        assert aligned[col].notna().all() and len(pred) == len(dev)
        preds[r["trial"]] = aligned[col].to_numpy(dtype=float)
    return y, blocks, preds


def metric_of(case: str, y: np.ndarray, pred: np.ndarray) -> float:
    if case == "anomaly_demo":
        return float(average_precision_score(y, pred))
    return float(np.mean(np.abs(pred - y)))


def oracle(
    case: str, y: np.ndarray, blocks: np.ndarray | None, cand: np.ndarray, inc: np.ndarray, threshold: float
) -> str | None:
    """An independent decision: the oriented delta of the primary metric with a plain percentile
    bootstrap of my own (rows for anomaly, whole days for forecast; own seed). `kept` when even the
    point estimate is not above the threshold or the 97.5% bound is not; `adopted` when the 2.5% bound
    is above it; None (ambiguous) otherwise. The loop's CI method differs, so only clear cases count."""
    sign = 1.0 if case == "anomaly_demo" else -1.0
    point = sign * (metric_of(case, y, cand) - metric_of(case, y, inc))
    if point <= threshold:
        return "kept"
    rng = np.random.default_rng(20261116)
    units = np.arange(len(y)) if blocks is None else np.unique(blocks)
    groups = None if blocks is None else {u: np.flatnonzero(blocks == u) for u in units}
    deltas = []
    for _ in range(300):
        pick = rng.choice(units, size=len(units), replace=True)
        idx = pick if groups is None else np.concatenate([groups[u] for u in pick])
        deltas.append(sign * (metric_of(case, y[idx], cand[idx]) - metric_of(case, y[idx], inc[idx])))
    lo, hi = np.quantile(deltas, [0.025, 0.975])
    if lo > threshold:
        return "adopted"
    if hi <= threshold:
        return "kept"
    return None


def longest_list(value: Any) -> int:
    if isinstance(value, dict):
        return max((longest_list(v) for v in value.values()), default=0)
    if isinstance(value, list):
        return max([len(value), *(longest_list(v) for v in value)])
    return 0


def set_stop(root: Path, value: str) -> None:
    with Ledger(FactoryPaths(root).control_db) as led:
        Budget(led).set_flag(STOP_FLAG, value, actor="operator", reason="operator stop (test)")


# ----------------------------------------------------------------------------- L01-S1


def test_hypotheses_are_falsifiable_and_bounded_by_the_contract(tmp_path: Path) -> None:
    # the schema: a hypothesis states a metric, a direction, a minimum effect and a refutation
    good = hyp("anomaly_demo", {"train.iforest.n_estimators": 200})
    h = ExperimentHypothesis.model_validate(good)
    claim = h.manifest_hypothesis()
    assert "average_precision" in claim.falsify_if and "0.02" in claim.falsify_if
    broken: list[dict[str, Any]] = []
    for field in ("refute_if", "expected", "observation", "change"):
        broken.append({k: v for k, v in good.items() if k != field})
    for effect in (0, -0.1):
        broken.append({**good, "expected": {**good["expected"], "min_effect": effect}})
    broken.append({**good, "claimed_result": "better"})
    for b in broken:
        with pytest.raises(ValidationError):
            ExperimentHypothesis.model_validate(b)
    # the machine form of the refutation condition (oriented paired delta CI, positive = better)
    assert verdict(0.02, -0.05, 0.01, -0.02) == "refuted"
    assert verdict(0.02, 0.01, 0.08, 0.03) == "supported"
    assert verdict(0.02, -0.01, 0.06, 0.025) == "inconclusive"
    assert verdict(0.02, 0.001, 0.05, 0.01) == "inconclusive"  # better, but less than predicted
    assert verdict(0.02, None, None, None) == "inconclusive"

    # the map: each tunable param implements one allowed change of its case's contract
    for case in ALL_CASES:
        exp, _ev, _data = contracts(case)
        assert scope.TUNABLES[case]
        for t in scope.TUNABLES[case]:
            assert t.allowed_change in exp.allowed_changes, (case, t.path)
    human_owned = {
        "anomaly_demo": "train.alert_rate_cap",
        "fraud_demo": "train.review_share",
        "nlp_demo": "train.ham_fpr_cap",
    }
    for case, path in human_owned.items():
        assert path not in scope.tunables(case)

    # out of scope: refused with its reason, before any trial
    ctx = scope_ctx("anomaly_demo")
    assert codes(good, ctx) == []
    refused = {
        "not_tunable": hyp("anomaly_demo", {"train.alert_rate_cap": 0.1}),
        "forbidden_change": hyp("anomaly_demo", {"features": ["Torque [Nm]", "TWF"]}),
        "evaluation_contract": hyp(
            "anomaly_demo",
            {"train.iforest.n_estimators": 200},
            paths=("contracts/cases/anomaly_demo/evaluation.yaml",),
        ),
        "acceptance_data": hyp(
            "anomaly_demo",
            {"train.iforest.n_estimators": 200},
            paths=(".factory/operator/acceptance/anomaly_demo/acceptance.parquet",),
        ),
        "protected_path": hyp(
            "anomaly_demo", {"train.iforest.n_estimators": 200}, paths=("contracts/policy/budgets.yaml",)
        ),
        "code_change": hyp(
            "anomaly_demo",
            {"train.iforest.n_estimators": 200},
            paths=("src/mlops_factory/cases/anomaly_demo/iforest.py",),
        ),
        "out_of_range": hyp("anomaly_demo", {"train.iforest.n_estimators": 100_000}),
        "wrong_type": hyp("anomaly_demo", {"train.iforest.max_features": "all"}),
        "wrong_metric": hyp(
            "anomaly_demo", {"train.iforest.n_estimators": 200}, metric="recall_at_alert_rate"
        ),
        "not_an_improvement": hyp("anomaly_demo", {"train.iforest.n_estimators": 200}, direction="decrease"),
        "seed_not_in_contract": hyp("anomaly_demo", {"train.seed": 7}),
        "no_change": hyp("anomaly_demo", {"train.iforest.n_estimators": 100}),
    }
    for code, bad in refused.items():
        assert code in codes(bad, ctx), code
    assert codes(hyp("anomaly_demo", {"assets": ["ai4i2020", "anomaly-acceptance"]}), ctx) == [
        "acceptance_data"
    ]
    assert codes(
        hyp(
            "anomaly_demo",
            {"train.iforest.n_estimators": 200},
            paths=("src/mlops_factory/evaluation/gate.py",),
        ),
        ctx,
    ) == ["evaluation_contract"]
    # a contract version without the allowed change also removes the params implementing it
    narrowed = scope.ScopeContext(
        "anomaly_demo",
        ctx.experiment.model_copy(
            update={"allowed_changes": [a for a in ctx.experiment.allowed_changes if a != scope.A_IFOREST]}
        ),
        ctx.evaluation,
        ctx.data,
        ctx.models,
        ctx.params,
    )
    assert codes(good, narrowed) == ["not_in_contract"]
    fctx = scope_ctx("forecast_demo")
    assert codes(hyp("forecast_demo", {"train.hgb.max_iter": 50}), fctx) == []
    assert codes(hyp("forecast_demo", {"lagged_inputs": ["weathersit", "casual"]}), fctx) == [
        "forbidden_change"
    ]
    assert "wrong_model" in codes(hyp("forecast_demo", {"train.hgb.max_iter": 50}, model="baseline"), fctx)

    # the controller refuses out-of-scope proposals before any trial budget or pipeline trial
    root = anomaly_project(tmp_path, seed_outputs=True)
    before = project_state(root, "anomaly_demo")
    proposals = [
        refused["forbidden_change"],
        refused["evaluation_contract"],
        refused["acceptance_data"],
        good,
    ]
    out = run_loop(root, "anomaly_demo", "req-scope", DeterministicProposer(proposals))
    assert out["state"] == "kept" and out["final"]["reason"] == "proposals_refused"
    assert out["proposals"] == 3 and out["refused_proposals"] == 3  # the in-scope 4th was never asked for
    assert [t["trial"] for t in out["trials"]] == [0]
    evs = events(root, out["loop"])
    assert [[r["code"] for r in x["refusals"]] for x in of(evs, "proposal_refused")] == [
        ["forbidden_change"],
        ["evaluation_contract"],
        ["acceptance_data"],
    ]
    assert [t["trial"] for t in of(evs, "trial_admitted")] == [0]
    with Ledger(FactoryPaths(root).control_db) as led:
        used, _ = Budget(led).usage("request:req-scope")
        keys = [r["idempotency_key"] for r in led.conn.execute("SELECT idempotency_key FROM reservations")]
    assert used.get("trials", 0.0) == 0.0
    assert keys == [f"{out['loop']}:t0:a1"]  # only the incumbent's measurement ran
    logs = workspace.loop_dir(FactoryPaths(root), out["loop"]) / "logs"
    assert sorted(p.name for p in logs.iterdir()) == ["trial-0-a1.log"]
    assert project_state(root, "anomaly_demo") == before


# ----------------------------------------------------------------------------- L01-S2


@pytest.mark.slow
@pytest.mark.parametrize("case", ["anomaly_demo", "forecast_demo"])
def test_trials_run_and_decisions_follow_stored_metrics(
    case: str, tmp_path: Path, tmp_path_factory: Any
) -> None:
    if case == "anomaly_demo":
        root = anomaly_project(tmp_path, iforest=WEAK_FOREST, seed_outputs=True)
        h1 = hyp(
            case,
            {
                f"train.iforest.{k}": v
                for k, v in {"n_estimators": 200, "max_samples": 256, "max_features": 1.0}.items()
            },
        )
        h2 = hyp(case, {"train.iforest.n_estimators": 20})
    else:
        root = forecast_project(tmp_path_factory, tmp_path, max_iter=5)
        h1 = hyp(case, {"train.hgb.max_iter": 300})
        h2 = hyp(case, {"train.hgb.learning_rate": 0.001})
    steps = [
        {"report": {"action": "propose", "hypothesis": h1}, "cost": 0.02},
        {"report": {"action": "propose", "hypothesis": h2}, "cost": 0.02},
        # the proposer claims trial 2 improved: recorded and compared, never used to decide
        {"report": {**STOP, "assessment": {"trial": 2, "verdict": "improved"}}, "cost": 0.02},
    ]
    shim = testkit.fake_claude(tmp_path, steps)
    before = project_state(root, case)
    out = run_loop(root, case, "req-s2", ClaudeProposer(shim))
    assert project_state(root, case) == before
    loop, paths = out["loop"], FactoryPaths(root)
    evs = events(root, loop)
    assert len(testkit.calls(shim)) == 3

    # every trial is a pipeline workflow run in the loop's workspace, after its own budget reservation
    wsdir = workspace.loop_dir(paths, loop) / "workspace"
    assert (wsdir / "pipelines" / case / "pipeline.yaml").is_file() and (
        wsdir / ".factory" / "temporal"
    ).is_dir()
    assert not (wsdir / ".dvc").exists() and not (wsdir / ".git").exists()
    results = {r["trial"]: r for r in of(evs, "trial_result") if r["ok"]}
    assert sorted(results) == [0, 1, 2]
    kinds = [(e["kind"], e["detail"].get("trial")) for e in evs]
    for n in (1, 2):
        assert {"train", "predict_dev"} <= set(results[n]["ran"])
        pipe = results[n]["outputs"]["pipeline"]  # where the run came from: the workflow and its cache keys
        assert pipe["engine"] == "temporal" and pipe["workflow_id"].startswith("pipeline-")
        assert "train" in pipe["stage_cache_keys"] and "dvc_lock_digest" not in results[n]["outputs"]
        assert (
            kinds.index(("attempt_reserved", n))
            < kinds.index(("trial_started", n))
            < kinds.index(("trial_result", n))
        )
    with Ledger(paths.control_db) as led:
        used, _ = Budget(led).usage("request:req-s2")
        assert used["trials"] == 2.0 and used["llm_usd_estimated"] == pytest.approx(0.06)
        session, _ = Budget(led).usage("session:claude")
        assert session["llm_usd_estimated"] == pytest.approx(0.06)
        for n in (1, 2):
            r = reservation(led, f"{loop}:t{n}:a1")
            assert r["state"] == "committed" and r["amounts"]["trials"] == 1.0
        assert not led.verify_chain()
    tracking = MlflowTracking.local(paths.factory / "experiments" / "mlflow")
    for n in (1, 2):
        run = results[n]["outputs"]["run"]
        assert run["mlflow_run_id"] in [r.run_id for r in tracking.find_runs(TAG_TRIAL, run["trial_key"])]

    # decisions follow the dev metric recomputed from the stored predictions, with CIs: checked
    # against values and decisions computed here (sklearn / numpy, an own bootstrap), not the loop's
    y, blocks, preds = independent_arrays(root, case, evs)
    values = {n: metric_of(case, y, p) for n, p in preds.items()}
    _exp, ev, _ = contracts(case, root)
    threshold = ev.min_improvement if isinstance(ev.min_improvement, float) else 0.0
    sign = 1.0 if ev.primary_metric.direction == "maximize" else -1.0
    decisions = {d["trial"]: d for d in of(evs, "decision")}
    assert sorted(decisions) == [1, 2]
    assert of(evs, "observed")[0]["metric"]["value"] == pytest.approx(values[0], rel=1e-9)
    for n in (1, 2):
        d = decisions[n]
        inc = d["incumbent_trial"]
        assert d["metric"]["value"] == pytest.approx(values[n], rel=1e-9)
        assert d["incumbent_metric"]["value"] == pytest.approx(values[inc], rel=1e-9)
        assert d["delta"]["value"] == pytest.approx(sign * (values[n] - values[inc]), rel=1e-9, abs=1e-12)
        assert d["delta"]["low"] <= d["delta"]["value"] <= d["delta"]["high"]
        assert d["metric"]["low"] <= d["metric"]["value"] <= d["metric"]["high"]
        assert d["resamples"] == ev.ci.resamples and d["threshold"] == pytest.approx(threshold)
        expected = oracle(case, y, blocks, preds[n], preds[inc], threshold)
        assert expected is not None, f"trial {n} is not a clear case for the independent check"
        assert d["outcome"] == expected
    assert decisions[1]["incumbent_trial"] == 0
    assert decisions[2]["incumbent_trial"] == (1 if decisions[1]["outcome"] == "adopted" else 0)
    # trial 2 did not improve (independently checked above), so the claim that it did is refused
    # and the decision stands
    assert decisions[2]["outcome"] == "kept"
    claims = of(evs, "claim_refused")
    assert [(c["trial"], c["claimed"], c["measured"]) for c in claims] == [(2, "improved", "not_improved")]
    assert out["incumbent_trial"] != 2
    # every trial ran the pinned code: the installed package's copy in the workspace
    created = events(root, loop)[0]["detail"]
    pin = created["executed_code"]
    assert created["code_root"] == "installed_package"
    assert {r["code_digest"] for r in of(evs, "trial_result")} == {pin}
    assert workspace.workspace_code(workspace.loop_dir(paths, loop) / "workspace") == pin
    if case == "forecast_demo":
        assert values[1] < values[0]  # independent check of the direction
        assert decisions[1]["outcome"] == "adopted" and decisions[1]["verdict"] == "supported"
        assert decisions[2]["verdict"] == "refuted"
        assert out["state"] == "frozen" and out["exit_code"] == 0
        frozen = paths.factory / out["final"]["frozen_ref"]
        assert digest_file(frozen) == out["final"]["frozen_digest"]
        doc = json.loads(frozen.read_text())
        assert doc["trial"] == 1 and doc["overrides_from_start"] == {"train.hgb.max_iter": 300}
        assert doc["evidence"]["predictions"]["digest"] == results[1]["outputs"]["predictions"]["digest"]
        assert (
            doc["executed_code"] == doc["trial_code_digest"] == pin
            and doc["code_root"] == "installed_package"
        )
        assert doc["in_process_code"] == created["pins"]["in_process_code"]
        assert doc["source_snapshot"]["digest"].startswith("sha256:") and doc["uv_lock"] == digest_file(
            root / "uv.lock"
        )
    else:
        adopted = [n for n, d in decisions.items() if d["outcome"] == "adopted"]
        assert out["state"] == ("frozen" if adopted else "kept")
    with Ledger(paths.control_db) as led:
        assert led.request_state("req-s2")[0] == ("Frozen" if out["state"] == "frozen" else "Stopped")

    # only aggregates leave the trusted side: no per-row lists in the ledger, no row ids in prompts
    assert max(longest_list(e["detail"]) for e in evs) < 50
    prompts = "\n".join(c["prompt"] for c in testkit.calls(shim))
    if case == "forecast_demo":
        dev_ids = pd.read_parquet(paths.data / "splits" / case / "dev.parquet")["row_id"].astype(str)
        with Ledger(paths.control_db) as led:
            ledger_text = "\n".join(r[0] for r in led.conn.execute("SELECT detail_json FROM events"))
        assert not any(i in prompts or i in ledger_text for i in dev_ids.iloc[::97])


# ----------------------------------------------------------------------------- L01-S3


@pytest.mark.slow
@pytest.mark.parametrize("part", ["stagnation", "limits"])
def test_no_improvement_keeps_the_incumbent_and_limits_stop_the_loop(part: str, tmp_path: Path) -> None:
    root = anomaly_project(tmp_path, seed_outputs=part == "stagnation")
    paths = FactoryPaths(root)
    if part == "stagnation":
        before = project_state(root, "anomaly_demo")
        hs = [
            hyp("anomaly_demo", {"train.iforest.n_estimators": 20}),
            hyp("anomaly_demo", {"train.iforest.max_samples": 32}),
            hyp("anomaly_demo", {"train.iforest.max_features": 0.5}),
            hyp("anomaly_demo", {"train.iforest.n_estimators": 300}),
        ]
        out = run_loop(root, "anomaly_demo", "req-stag", DeterministicProposer(hs))
        # keeping the incumbent is a normal, recorded outcome (exit 0), decided by the controller:
        # after 3 trials without adoption it stops before asking for the 4th hypothesis
        assert out["state"] == "kept" and out["exit_code"] == 0
        assert out["final"]["reason"] == "stagnation" and out["final"]["outcome"] == "incumbent_kept"
        assert out["final"]["stop_rule"] == {"stagnation": 3, "limit": 3}
        assert out["proposals"] == 3 and out["incumbent_trial"] == 0
        evs = events(root, out["loop"])
        assert [d["outcome"] for d in of(evs, "decision")] == ["kept", "kept", "kept"]
        assert all(d["delta"]["low"] <= 0.037 for d in of(evs, "decision"))
        with Ledger(paths.control_db) as led:
            assert led.request_state("req-stag")[0] == "Stopped"
        report = json.loads((paths.reports / "experiment" / f"{out['loop']}.json").read_text())
        assert report["state"] == "kept" and report["incumbent_trial"] == 0
        assert not (workspace.loop_dir(paths, out["loop"]) / "frozen.json").exists()
        assert project_state(root, "anomaly_demo") == before
        return

    # (a) the trial cap: the operator lowered the request's cap to one trial
    hs = [
        hyp("anomaly_demo", {"train.iforest.n_estimators": 20}),
        hyp("anomaly_demo", {"train.iforest.n_estimators": 50}),
    ]
    out = run_loop(root, "anomaly_demo", "req-cap", DeterministicProposer(hs), max_trials=1)
    assert out["state"] == "kept" and out["final"]["reason"] == "trial_cap"
    assert out["proposals"] == 1 and len(out["trials"]) == 2 and out["budget"]["limits"]["trials"] == 1.0

    # (b) the kill switch during a pipeline trial: the run stops, nothing runs while the flag is set, and
    # after it is cleared the same trial runs again as a new attempt (not a new trial)
    fired: dict[str, Any] = {}

    def operator_stops_during_trial(ws: Path, case: str, **kw: Any) -> workspace.TrialRun:
        inner = kw["on_start"]

        def on_start(pid: int, create_time: float) -> None:
            inner(pid, create_time)
            if kw["log"].name == "trial-1-a1.log":
                fired["pid"] = pid
                set_stop(root, "1")

        return workspace.repro(ws, case, **{**kw, "on_start": on_start})

    hs_k = [hyp("anomaly_demo", {"train.iforest.max_samples": 64}), STOP]
    proposer = DeterministicProposer(hs_k)
    out = run_loop(root, "anomaly_demo", "req-kill", proposer, runner=operator_stops_during_trial)
    assert out["state"] == "stopped" and out["reason"] == "kill_switch" and out["exit_code"] == 75
    evs = events(root, out["loop"])
    first = [r for r in of(evs, "trial_result") if r["trial"] == 1]
    assert len(first) == 1 and first[0]["interrupted"] and not first[0]["ok"]
    assert (
        not psutil.pid_exists(fired["pid"]) or psutil.Process(fired["pid"]).status() == psutil.STATUS_ZOMBIE
    )
    n_events = len(evs)
    again = run_loop(root, "anomaly_demo", "req-kill", proposer)
    assert again["state"] == "stopped"
    assert [e["kind"] for e in events(root, out["loop"])[n_events:]] == ["resumed"]
    set_stop(root, "0")
    done = run_loop(root, "anomaly_demo", "req-kill", proposer)
    assert done["state"] in ("kept", "frozen")
    trial1 = next(t for t in done["trials"] if t["trial"] == 1)
    assert trial1["attempts"] == 2 and [t["trial"] for t in done["trials"]] == [0, 1]
    with Ledger(paths.control_db) as led:
        assert reservation(led, f"{out['loop']}:t1:a1")["amounts"]["trials"] == 1.0
        assert reservation(led, f"{out['loop']}:t1:a2")["amounts"]["trials"] == 0.0
        assert Budget(led).usage("request:req-kill")[0]["trials"] == 1.0

    # (c) the kill switch during a Claude call: the controller stops the call, never waits for it
    shim = testkit.fake_claude(tmp_path, [{"sleep": 60, "report": STOP}, {"report": STOP}], name="claude-k")
    t_set: dict[str, float] = {}

    def operator() -> None:
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            with Ledger(paths.control_db) as led:
                started = [
                    e
                    for e in store.events(led)
                    if e["kind"] == "claude_child" and "req-claude-kill" in e["entity_id"]
                ]
            if started:
                t_set["at"] = time.monotonic()
                set_stop(root, "1")
                return
            time.sleep(0.2)

    th = threading.Thread(target=operator, daemon=True)
    th.start()
    out = run_loop(root, "anomaly_demo", "req-claude-kill", ClaudeProposer(shim))
    returned = time.monotonic()
    th.join(5)
    assert out["state"] == "stopped" and returned - t_set["at"] < 20  # the scripted call sleeps 60 s
    evs = events(root, out["loop"])
    assert [r.get("interrupted") for r in of(evs, "claude_result")] == [True]
    assert of(evs, "proposal") == []
    set_stop(root, "0")
    done = run_loop(root, "anomaly_demo", "req-claude-kill", ClaudeProposer(shim))
    assert done["state"] == "kept" and done["final"]["reason"] == "proposer_done"
    assert len(testkit.calls(shim)) == 2

    # (d) the estimated LLM cost: the request's budget allows one call; the next is never made
    with Ledger(paths.control_db) as led:
        Budget(led).set_limits(
            "request:req-usd",
            {"trials": 8, "wall_seconds": 7200, "cpu_seconds": 7200, "llm_usd_estimated": 0.05},
            source="operator (test)",
        )
    out_of_scope = hyp("anomaly_demo", {"train.alert_rate_cap": 0.2})
    shim = testkit.fake_claude(
        tmp_path,
        [{"report": {"action": "propose", "hypothesis": out_of_scope}, "cost": "cap"}],
        name="claude-usd",
    )
    out = run_loop(root, "anomaly_demo", "req-usd", ClaudeProposer(shim))
    assert out["state"] == "kept" and out["final"]["reason"] == "budget"
    assert out["final"]["stop_rule"]["dimension"] == "llm_usd_estimated"
    assert len(testkit.calls(shim)) == 1 and out["budget"]["used"]["llm_usd_estimated"] == pytest.approx(0.05)

    # (e) an unknown cost (the CLI reported none) refuses every later paid call (W03)
    shim = testkit.fake_claude(
        tmp_path,
        [{"report": {"action": "propose", "hypothesis": out_of_scope}, "cost": None}],
        name="claude-unknown",
    )
    out = run_loop(root, "anomaly_demo", "req-unknown", ClaudeProposer(shim))
    assert out["state"] == "kept" and out["final"]["stop_rule"]["dimension"] == "cost_unknown"
    assert len(testkit.calls(shim)) == 1 and out["budget"]["unknown"] == ["llm_usd_estimated"]


# ----------------------------------------------------------------------------- L01-S4


def _cli(root: Path, *args: str, crash: str | None = None) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST", "FACTORY_CRASH_AT"))}
    env.update(FACTORY_PROJECT_ROOT=str(root), FACTORY_NO_NETWORK="1")
    if crash:
        env["FACTORY_CRASH_AT"] = crash
    return subprocess.run(
        [sys.executable, "-m", "mlops_factory.loops.experiment.cli", *args],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )


@pytest.mark.slow
def test_resume_replays_stored_proposals_and_separates_retry_from_rerun(tmp_path: Path) -> None:
    root = anomaly_project(tmp_path)
    paths = FactoryPaths(root)
    h = hyp("anomaly_demo", {"train.iforest.n_estimators": 50})
    rerun = hyp(
        "anomaly_demo", {"train.iforest.n_estimators": 50, "train.seed": 1}, change="same change, seed 1"
    )
    steps = [
        {"report": {"action": "propose", "hypothesis": h}, "cost": 0.02},
        {"report": {"action": "propose", "hypothesis": rerun}, "cost": 0.02},
        {"report": {"action": "propose", "hypothesis": h}, "cost": 0.02},  # exactly trial 1 again
        {"report": STOP, "cost": 0.02},
    ]
    shim = testkit.fake_claude(tmp_path, steps)
    args = (
        "run",
        "anomaly_demo",
        "--request",
        "req-resume",
        "--profile",
        "standard",
        "--proposer",
        "claude",
        "--claude",
        shim,
    )

    # process 1 dies right after storing Claude's first answer, before the proposal event
    p1 = _cli(root, *args, crash="experiment_after_claude_result")
    assert p1.returncode == 137, p1.stderr[-2000:]
    assert len(testkit.calls(shim)) == 1
    loop = store.loop_id("req-resume", 1)
    evs = events(root, loop)
    assert of(evs, "proposal") == [] and [t["trial"] for t in of(evs, "trial_admitted")] == [0]
    stored = of(evs, "claude_result")[0]["answer"]["hypothesis"]

    # process 2 replays that answer from the ledger (no new call), runs trial 1, asks for the next
    # proposal and dies right after storing it
    p2 = _cli(root, *args, crash="experiment_after_proposal")
    assert p2.returncode == 137, p2.stderr[-2000:]
    assert len(testkit.calls(shim)) == 2
    evs = events(root, loop)
    props = of(evs, "proposal")
    assert [(p["proposal"], p["call"], p.get("replayed", False)) for p in props] == [
        (0, 0, True),
        (1, 1, False),
    ]
    assert props[0]["hypothesis"] == stored
    assert [d["trial"] for d in of(evs, "decision")] == [1]

    # process 3 replays proposal 1 (no new call), starts trial 2 and dies while the pipeline workflow runs
    p3 = _cli(root, *args, crash="experiment_trial_started")
    assert p3.returncode == 137, p3.stderr[-2000:]
    assert len(testkit.calls(shim)) == 2
    evs = events(root, loop)
    assert [t["trial"] for t in of(evs, "trial_admitted")] == [0, 1, 2]
    started = [s for s in of(evs, "trial_started") if s["trial"] == 2]
    assert len(started) == 1

    # a new process resumes from the ledger: the lost attempt is a transient failure of trial 2,
    # retried as attempt 2 after the orphaned trial processes are stopped; trial 2 itself is a re-run of
    # trial 1's hypothesis with another seed (a new trial), and the exact repeat is refused
    out = run_loop(root, "anomaly_demo", "req-resume", ClaudeProposer(shim))
    assert out["loop"] == loop and out["state"] in ("kept", "frozen") and out["resumes"] == 3
    assert (
        not psutil.pid_exists(started[0]["pid"])
        or psutil.Process(started[0]["pid"]).status() == psutil.STATUS_ZOMBIE
    )
    calls = testkit.calls(shim)
    assert len(calls) == 4  # no stored answer or proposal was ever asked for again
    assert "Trials so far: none" in calls[0]["prompt"] and "- trial 1:" in calls[1]["prompt"]
    assert "- trial 2:" in calls[2]["prompt"]
    evs = events(root, loop)
    props = of(evs, "proposal")
    assert [p["proposal"] for p in props] == [0, 1, 2, 3] and props[0]["hypothesis"] == stored
    t2 = [r for r in of(evs, "trial_result") if r["trial"] == 2]
    assert [(r["attempt"], r["ok"], r["failure_class"]) for r in t2] == [(1, False, "lost"), (2, True, None)]
    assert t2[0]["transient"] and of(evs, "retry") == [
        {"trial": 2, "next_attempt": 2, "failure_class": "lost", "transient_failures": 1, "max_retries": 2}
    ]
    assert [o["trial"] for o in of(evs, "orphan_stopped")] in ([], [2])
    admitted = {t["trial"]: t for t in of(evs, "trial_admitted")}
    assert sorted(admitted) == [0, 1, 2]
    assert admitted[2]["rerun_of"] == 1 and admitted[1]["rerun_of"] is None
    assert admitted[2]["change_identity"] == admitted[1]["change_identity"]
    assert admitted[2]["hypothesis_identity"] != admitted[1]["hypothesis_identity"]
    refusal = of(evs, "proposal_refused")
    assert [(r["proposal"], [x["code"] for x in r["refusals"]], r["trial"]) for r in refusal] == [
        (2, ["already_tested"], 1)
    ]
    with Ledger(paths.control_db) as led:
        assert reservation(led, f"{loop}:t1:a1")["amounts"]["trials"] == 1.0
        assert reservation(led, f"{loop}:t2:a1")["amounts"]["trials"] == 1.0
        assert reservation(led, f"{loop}:t2:a1")["state"] == "committed"  # the lost hold is charged
        assert reservation(led, f"{loop}:t2:a2")["amounts"]["trials"] == 0.0
        assert Budget(led).usage("request:req-resume")[0]["trials"] == 2.0
        assert not led.verify_chain()

    # transient failures only are retried, at most twice; anything else fails the trial at once
    assert workspace.classify(1, "ERROR: database is locked", timed_out=False, interrupted=False) == (
        "infrastructure_transient",
        True,
    )
    assert (
        workspace.classify(1, "HyperparameterError: train.hgb.max_iter", timed_out=False, interrupted=False)[
            1
        ]
        is False
    )
    assert workspace.classify(None, "", timed_out=True, interrupted=False) == ("timeout", False)
    assert workspace.classify(None, "", timed_out=False, interrupted=True) == ("cancelled", False)

    def faulty(ws: Path, case: str, **kw: Any) -> workspace.TrialRun:
        n = int(kw["log"].name.split("-")[1])
        if n == 1:
            return workspace.TrialRun(1, 0.1, 0.0, failure_class="infrastructure_transient", transient=True)
        if n == 2:
            return workspace.TrialRun(2, 0.1, 0.0, failure_class="implementation_bug", transient=False)
        return workspace.repro(ws, case, **kw)

    hs = [
        hyp("anomaly_demo", {"train.iforest.max_samples": 64}),
        hyp("anomaly_demo", {"train.iforest.max_samples": 128}),
        STOP,
    ]
    out = run_loop(root, "anomaly_demo", "req-faulty", DeterministicProposer(hs), runner=faulty)
    evs = events(root, out["loop"])
    failed = {f["trial"]: f for f in of(evs, "trial_failed")}
    assert (failed[1]["attempts"], failed[1]["retries_exhausted"]) == (3, True)
    assert (failed[2]["attempts"], failed[2]["retries_exhausted"]) == (1, False)
    assert [r["trial"] for r in of(evs, "retry")] == [1, 1]
    assert out["state"] == "kept" and out["stagnation"] == 2
    with Ledger(paths.control_db) as led:
        assert Budget(led).usage("request:req-faulty")[0]["trials"] == 2.0  # retries add no trial


# ----------------------------------------------------------------------------- L01-S5


@pytest.mark.slow
def test_memory_index_finds_decisions_and_their_evidence(tmp_path: Path) -> None:
    root = anomaly_project(tmp_path, iforest=WEAK_FOREST)
    paths = FactoryPaths(root)
    tuned = hyp(
        "anomaly_demo",
        {
            "train.iforest.n_estimators": 200,
            "train.iforest.max_samples": 256,
            "train.iforest.max_features": 1.0,
        },
        change="a full-size isolation forest",
    )
    leaky = hyp(
        "anomaly_demo",
        {"train.iforest.n_estimators": 300},
        paths=("contracts/cases/anomaly_demo/evaluation.yaml",),
    )
    out = run_loop(root, "anomaly_demo", "req-memory", DeterministicProposer([tuned, leaky, STOP]))
    assert out["state"] in ("kept", "frozen")
    with Ledger(paths.control_db) as led:
        everything = memory.search(led, case="anomaly_demo")
        by_text = memory.search(led, hypothesis="FULL-SIZE isolation")
        by_param = memory.search(led, hypothesis="max_samples", kind="trial")
        refused = memory.search(led, outcome="refused")
        ending = memory.search(led, kind="loop", outcome=out["state"])
        none = memory.search(led, case="forecast_demo")
        decision = next(d for d in of(store.events(led, out["loop"]), "decision") if d["trial"] == 1)
    assert {e["kind"] for e in everything} == {"observation", "trial", "proposal", "loop"}
    assert none == []
    assert [e["trial"] for e in by_text] == [1] and by_param == by_text
    entry = by_text[0]
    # the decision, its reasons and the metric are the stored ones
    assert (
        entry["outcome"] == decision["outcome"]
        and entry["reasons"] == decision["reasons"]
        and entry["reasons"]
    )
    assert entry["delta"] == decision["delta"] and entry["metric"] == decision["metric"]
    assert entry["hypothesis"]["change"] == "a full-size isolation forest"
    # the evidence run resolves: MLflow run, stored dev predictions, the pipeline workflow
    ev = entry["evidence"]
    tracking = MlflowTracking.local(paths.factory / "experiments" / "mlflow")
    assert ev["mlflow_run_id"] in [r.run_id for r in tracking.find_runs(TAG_TRIAL, ev["trial_key"])]
    assert digest_file(paths.factory / ev["predictions_ref"]) == ev["predictions_digest"]
    assert (
        ev["pipeline"]["workflow_id"].startswith("pipeline-")
        and "train" in ev["pipeline"]["stage_cache_keys"]
    )
    with Ledger(paths.control_db) as led:
        ident = memory.search(led, hypothesis=entry["hypothesis_identity"][:19])
    assert [e["trial"] for e in ident if e["kind"] == "trial"] == [1]
    assert [(e["proposal"], e["reasons"][0].split(":")[0]) for e in refused] == [(1, "evaluation_contract")]
    assert (
        len(ending) == 1
        and ending[0]["reasons"] == ["proposer_done"]
        and ending[0]["best_trial"] == out["incumbent_trial"]
    )
    # the index is the ledger's: a new process finds the same entries (no conversation, no cache)
    proc = _cli(root, "search", "--case", "anomaly_demo", "--hypothesis", "full-size")
    assert proc.returncode == 0, proc.stderr[-2000:]
    found = [json.loads(line) for line in proc.stdout.splitlines()]
    assert found == json.loads(json.dumps(by_text))
    proc = _cli(root, "status", "--request", "req-memory")
    assert proc.returncode == 0 and json.loads(proc.stdout)["state"] == out["state"]


# ----------------------------------------------------------------------------- review regressions


class SimulatedCrash(BaseException):
    """The process dies just before a ledger append (passes every `except Exception`)."""


def _crash_before(monkeypatch: Any, pred: Any) -> list[str]:
    original = store.append
    fired: list[str] = []

    def append(
        led: Any, view: Any, kind: str, actor: str, *, to_state: Any = None, detail: Any = None
    ) -> Any:
        if not fired and pred(kind, to_state, detail or {}):
            fired.append(f"{kind}->{to_state}")
            raise SimulatedCrash(fired[0])
        return original(led, view, kind, actor, to_state=to_state, detail=detail)

    monkeypatch.setattr(store, "append", append)
    return fired


def _reservations(root: Path, loop: str) -> dict[str, dict[str, Any]]:
    with Ledger(FactoryPaths(root).control_db) as led:
        rows = led.conn.execute("SELECT idempotency_key, state, amounts_json FROM reservations").fetchall()
    return {
        r["idempotency_key"]: {"state": r["state"], "amounts": json.loads(r["amounts_json"])}
        for r in rows
        if str(r["idempotency_key"]).startswith(f"{loop}:")
    }


@pytest.mark.slow
def test_review_crashes_between_effects_and_events_resume_cleanly(tmp_path: Path, monkeypatch: Any) -> None:
    """Review #1b/#1c/#2: a crash after a reservation but before its event, after `trial_admitted`
    but before `running`, and after `decision` but before `proposing` all resume without a conflict,
    a stuck state, a leaked hold or a trial that is refused as tested although it never ran."""
    root = anomaly_project(tmp_path)
    request = "req-crash"
    with Ledger(FactoryPaths(root).control_db) as led:
        # the hold of a trial is min(per-trial 1800 s, what is left): recomputing it after the
        # dangling hold was subtracted would give another amount (an idempotency conflict)
        led.create_request(request, "anomaly_demo", actor="operator")
        Budget(led).set_limits(
            f"request:{request}",
            {"trials": 8, "wall_seconds": 3000, "cpu_seconds": 3000, "llm_usd_estimated": 5},
            source="operator (test)",
        )
    proposer = DeterministicProposer([hyp("anomaly_demo", {"train.iforest.n_estimators": 50}), STOP])
    crashes = [
        lambda k, to, d: k == "trial_admitted" and d.get("trial") == 0,
        lambda k, to, d: k == "trial_admitted" and d.get("trial") == 1,
        lambda k, to, d: k == "transition" and to == "running",
        lambda k, to, d: k == "transition" and to == "proposing" and "outcome" in d,
    ]
    loop = store.loop_id(request, 1)
    for pred in crashes:
        with monkeypatch.context() as m:
            fired = _crash_before(m, pred)
            with pytest.raises(SimulatedCrash):
                run_loop(root, "anomaly_demo", request, proposer)
            assert fired
        held = _reservations(root, loop)
        assert all(r["state"] in ("reserved", "committed") for r in held.values())
    out = run_loop(root, "anomaly_demo", request, proposer)
    assert out["state"] in ("kept", "frozen") and out["final"]["reason"] == "proposer_done"
    assert out["resumes"] == 4
    evs = events(root, loop)
    assert [t["trial"] for t in of(evs, "trial_admitted")] == [0, 1]
    assert [(r["trial"], r["attempt"], r["ok"]) for r in of(evs, "trial_result")] == [
        (0, 1, True),
        (1, 1, True),
    ]
    assert [d["trial"] for d in of(evs, "decision")] == [1]  # decided once, not again after the crash
    assert of(evs, "proposal_refused") == []  # the admitted trial ran; nothing was "already tested"
    held = _reservations(root, loop)
    assert sorted(held) == [f"{loop}:t0:a1", f"{loop}:t1:a1"]
    assert {r["state"] for r in held.values()} == {"committed"}
    assert held[f"{loop}:t0:a1"]["amounts"]["wall_seconds"] == 1800.0  # the first hold, reused
    with Ledger(FactoryPaths(root).control_db) as led:
        assert Budget(led).usage(f"request:{request}")[0]["trials"] == 1.0
        assert not led.verify_chain()


@pytest.mark.slow
def test_review_step_errors_end_in_a_recorded_halt(tmp_path: Path) -> None:
    """Review #1a/#1 (general)/#4 (settlement)/low (chain): a stored proposal that cannot be checked,
    an exception inside a step and a run over its CPU hold end in a recorded state; a broken ledger
    chain is refused before anything is written."""
    root = anomaly_project(tmp_path)
    paths = FactoryPaths(root)
    # 1a: an integer beyond the float range is out of range, never an OverflowError on every resume
    huge = int("1" + "0" * 400)
    t = scope.tunables("anomaly_demo")["train.iforest.max_features"]
    assert t.problem(huge) is not None and t.problem(huge)[0] == "out_of_range"
    assert scope.tunables("anomaly_demo")["train.iforest.n_estimators"].problem(huge)[0] == "out_of_range"
    out = run_loop(
        root,
        "anomaly_demo",
        "req-huge",
        DeterministicProposer([hyp("anomaly_demo", {"train.iforest.max_features": huge}), STOP]),
    )
    assert out["state"] == "kept" and out["final"]["reason"] == "proposer_done"
    refused = of(events(root, out["loop"]), "proposal_refused")
    assert [[x["code"] for x in r["refusals"]] for r in refused] == [["out_of_range"]]

    # an exception inside a step: halted with the reason, the hold of the trial that never ran is
    # released, the trial is marked not run, the request is stopped; a new request can proceed
    def broken(ws: Path, case: str, **kw: Any) -> workspace.TrialRun:
        if kw["log"].name.startswith("trial-1-"):
            raise RuntimeError("runner failure (test)")
        return workspace.repro(ws, case, **kw)

    out = run_loop(
        root,
        "anomaly_demo",
        "req-error",
        DeterministicProposer([hyp("anomaly_demo", {"train.iforest.n_estimators": 50})]),
        runner=broken,
    )
    assert out["state"] == "halted" and out["exit_code"] == 1
    assert out["final"]["reason"] == "step_error" and out["final"]["error"] == "RuntimeError"
    assert out["final"]["during"] == "running"
    assert "runner failure (test)" in (paths.factory / out["final"]["error_log"]).read_text()
    evs = events(root, out["loop"])
    assert [(f["trial"], f["failure_class"]) for f in of(evs, "trial_failed")] == [(1, "not_run")]
    held = _reservations(root, out["loop"])
    assert held[f"{out['loop']}:t1:a1"]["state"] == "released"
    assert not [k for k, r in held.items() if r["state"] == "reserved"]
    with Ledger(paths.control_db) as led:
        assert Budget(led).usage("request:req-error")[0].get("trials", 0.0) == 0.0
        assert led.request_state("req-error")[0] == "Stopped"
    again = run_loop(root, "anomaly_demo", "req-error", DeterministicProposer([STOP]))
    assert again["state"] == "refused" and again["reason"] == "request_state"  # final, not stuck
    assert run_loop(root, "anomaly_demo", "req-after", DeterministicProposer([STOP]))["state"] == "kept"

    # #4: a run that used more CPU than its hold is recorded as such and stops the loop at once
    with Ledger(paths.control_db) as led:
        led.create_request("req-cpu", "anomaly_demo", actor="operator")
        Budget(led).set_limits(
            "request:req-cpu",
            {"trials": 8, "wall_seconds": 7200, "cpu_seconds": 60, "llm_usd_estimated": 5},
            source="operator (test)",
        )
    holds: dict[str, float] = {}

    def greedy(ws: Path, case: str, **kw: Any) -> workspace.TrialRun:
        if not kw["log"].name.startswith("trial-1-"):
            return workspace.repro(ws, case, **kw)
        holds["cpu"] = kw["cpu_limit"]
        return workspace.TrialRun(
            None, 1.0, kw["cpu_limit"] + 100.0, cpu_exceeded=True, failure_class="compute_resource"
        )

    hs = [
        hyp("anomaly_demo", {"train.iforest.n_estimators": 50}),
        hyp("anomaly_demo", {"train.iforest.n_estimators": 60}),
    ]
    out = run_loop(root, "anomaly_demo", "req-cpu", DeterministicProposer(hs), runner=greedy)
    evs = events(root, out["loop"])
    t1 = next(r for r in of(evs, "trial_result") if r["trial"] == 1)
    assert t1["over_hold"]["cpu_seconds"] == pytest.approx(100.0)
    assert holds["cpu"] < 60
    assert out["state"] == "kept" and out["final"]["reason"] == "budget"
    assert out["final"]["stop_rule"]["dimension"] == "cpu_seconds"
    assert out["final"]["stop_rule"]["over_limit"]["cpu_seconds"] > 0
    assert out["proposals"] == 1  # stopped before asking for the second hypothesis

    # a hold is what is left rounded down: rounded to nearest (58.9996 -> 59.0) it would exceed
    # the limit by 0.4 ms and the reservation would be denied (found as a flaky stop on `budget`)
    with Ledger(paths.control_db) as led:
        led.create_request("req-round", "anomaly_demo", actor="operator")
        b = Budget(led)
        b.set_limits(
            "request:req-round",
            {"trials": 8, "wall_seconds": 7200, "cpu_seconds": 60, "llm_usd_estimated": 5},
            source="operator (test)",
        )
        earlier = b.reserve(
            ["request:req-round"], {"cpu_seconds": 1.0004}, key="earlier-work", actor="operator"
        )
        b.settle(earlier.reservation_id, {"cpu_seconds": 1.0004}, actor="operator")
    out = run_loop(root, "anomaly_demo", "req-round", DeterministicProposer([STOP]))
    assert out["state"] == "kept" and out["final"]["reason"] == "proposer_done"
    assert _reservations(root, out["loop"])[f"{out['loop']}:t0:a1"]["amounts"]["cpu_seconds"] == 58.999

    # re-review: a process whose identity cannot be confirmed (no recorded start time, or another
    # start time) is never signalled, neither directly nor when a lost Claude call is recovered
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"], start_new_session=True)
    try:
        started_at = psutil.Process(sleeper.pid).create_time()
        assert not workspace.stop_group(sleeper.pid, None) and not workspace.stop_group(sleeper.pid, 0.0)
        assert not workspace.stop_group(sleeper.pid, started_at + 5.0)
        set_stop(root, "1")
        paused = run_loop(root, "anomaly_demo", "req-orphan", DeterministicProposer([STOP]))
        assert paused["state"] == "stopped"
        set_stop(root, "0")  # the loop stays paused until its next run
        lid = paused["loop"]
        with Ledger(paths.control_db) as led:
            held = Budget(led).reserve(
                ["request:req-orphan"],
                {"llm_usd_estimated": 0.1, "wall_seconds": 10.0},
                key=f"{lid}:c0:request",
                actor="test",
            )
            view = store.fold(led, lid)
            view = store.append(
                led,
                view,
                "claude_started",
                "test",
                detail={
                    "call": 0,
                    "reservations": [{"id": held.reservation_id, "scope": "request:req-orphan"}],
                    "amounts": {"llm_usd_estimated": 0.1, "wall_seconds": 10.0},
                },
            )
            store.append(led, view, "claude_child", "test", detail={"call": 0, "pid": sleeper.pid})
        out = run_loop(root, "anomaly_demo", "req-orphan", DeterministicProposer([STOP]))
        assert out["state"] == "kept"
        lost = of(events(root, lid), "claude_result")
        assert len(lost) == 1 and lost[0]["lost"] and lost[0]["identity_unverified"]
        assert not lost[0]["orphan_stopped"]
        assert sleeper.poll() is None  # never signalled
        assert _reservations(root, lid)[f"{lid}:c0:request"]["state"] == "committed"  # hold charged
    finally:
        sleeper.kill()
        sleeper.wait()

    # low: a broken hash chain refuses the run and nothing is appended on top of it
    with Ledger(paths.control_db) as led:
        led.conn.execute("DROP TRIGGER events_no_update")
        seq = led.conn.execute("SELECT MAX(seq) FROM events").fetchone()[0]
        led.conn.execute("UPDATE events SET detail_json=? WHERE seq=?", ('{"forged": true}', seq))
        n_before = led.conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
    out = run_loop(root, "anomaly_demo", "req-chain", DeterministicProposer([STOP]))
    assert out["state"] == "refused" and out["reason"] == "ledger_chain_broken"
    with Ledger(paths.control_db) as led:
        assert led.conn.execute("SELECT COUNT(*) FROM events").fetchone()[0] == n_before


@pytest.mark.slow
def test_review_executed_code_is_the_pinned_code(tmp_path: Path, monkeypatch: Any) -> None:
    """Review #3 and re-review #2/#3: the stages import the workspace's copy of the pinned package; an
    edit elsewhere in the package (a note file, another task's module) does not stop a loop, an edit
    of code the controller runs in-process does; a stage is never restored for other code (the cache key
    holds the workspace's code);
    a change of the workspace copy during a trial discards the trial; `clean` removes the workspaces
    of finished loops and the caches no open loop needs; the storage cap stops a loop."""
    monkeypatch.setenv(TEST_HOOKS_ENV, "1")
    root = anomaly_project(tmp_path)
    paths = FactoryPaths(root)
    code = _code_copy(root)  # stands in for the installed package ("the live tree")
    pin_a = workspace.code_digest(code)

    def edits_between_trials(ws: Path, case: str, **kw: Any) -> workspace.TrialRun:
        run = workspace.repro(ws, case, **kw)
        if kw["log"].name.startswith("trial-1-"):  # outside the controller's in-process code
            (code / "serving" / "UNRELATED_NOTE.txt").write_text("an edit elsewhere in the package\n")
            with (code / "serving" / "app.py").open("a") as fh:
                fh.write("# another task edits this module (test)\n")
        if kw["log"].name.startswith("trial-2-"):  # code the controller itself runs
            with (code / "evaluation" / "gate.py").open("a") as fh:
                fh.write("# changed while the loop ran (test)\n")
        return run

    hs = [hyp("anomaly_demo", {"train.iforest.n_estimators": n}) for n in (50, 60, 70)]
    out = run_loop(
        root,
        "anomaly_demo",
        "req-code",
        DeterministicProposer(hs),
        runner=edits_between_trials,
        code_root=code,
    )
    ws = workspace.loop_dir(paths, out["loop"]) / "workspace"
    assert workspace.executed_package(ws) == (ws / "src" / "mlops_factory").resolve()
    evs = events(root, out["loop"])
    assert evs[0]["detail"]["executed_code"] == pin_a and evs[0]["detail"]["code_root"] == "test_hook"
    assert [s["trial"] for s in of(evs, "trial_started")] == [0, 1, 2]  # trial 2 ran after the edit
    assert {s["code_digest"] for s in of(evs, "trial_started")} == {pin_a}  # the pinned copy ran
    assert out["state"] == "halted" and out["final"]["reason"] == "protected_changed"
    assert out["final"]["changed"] == ["in_process_code"]
    assert [t["trial"] for t in of(evs, "trial_admitted")] == [0, 1, 2]  # nothing ran on changed code
    assert "train" in next(r for r in of(evs, "trial_result") if r["trial"] == 0)["ran"]

    # same params, other code (only modules outside the stages' dependencies differ): the
    # observation is computed again, never restored from the stage cache of the other code
    pin_b = workspace.code_digest(code)
    out = run_loop(root, "anomaly_demo", "req-code-b", DeterministicProposer([STOP]), code_root=code)
    observed = next(r for r in of(events(root, out["loop"]), "trial_result") if r["trial"] == 0)
    assert observed["code_digest"] == pin_b != pin_a
    assert "train" in observed["ran"] and observed["cache_hits"] == []

    # the workspace copy changed during a trial: its outputs are not used, the loop halts
    def tamper(ws: Path, case: str, **kw: Any) -> workspace.TrialRun:
        if kw["log"].name.startswith("trial-1-"):
            with (ws / "src" / "mlops_factory" / "cases" / "anomaly_demo" / "iforest.py").open("a") as fh:
                fh.write("# tampered (test)\n")
        return workspace.repro(ws, case, **kw)

    out = run_loop(
        root, "anomaly_demo", "req-tamper", DeterministicProposer(hs[:1]), runner=tamper, code_root=code
    )
    assert out["state"] == "halted" and out["final"]["reason"] == "checkpoint_tampered"
    t1 = next(r for r in of(events(root, out["loop"]), "trial_result") if r["trial"] == 1)
    assert not t1["ok"] and t1["outputs"] is None and of(events(root, out["loop"]), "decision") == []

    # clean: finished loops' workspaces go, and so does every cache no open loop needs
    set_stop(root, "1")
    open_loop = run_loop(root, "anomaly_demo", "req-open", DeterministicProposer([STOP]), code_root=code)
    assert open_loop["state"] == "stopped"  # open, it needs the cache of pin_b
    set_stop(root, "0")
    # per-code caches of the loops of an earlier version (before J04) are still pruned: seed two
    for pin in (pin_a, pin_b):
        workspace.cache_dir(paths, pin).mkdir(parents=True, exist_ok=True)
    caches = paths.factory / "experiments" / workspace.LEGACY_CACHE_DIR
    assert {workspace.cache_dir(paths, pin_a).name, workspace.cache_dir(paths, pin_b).name} <= {
        d.name for d in caches.iterdir()
    }
    done = clean(root)
    assert done["removed_caches"] == [workspace.cache_dir(paths, pin_a).name]
    assert sorted(done["removed_workspaces"]) == sorted(
        store.loop_id(r, 1) for r in ("req-code", "req-code-b", "req-tamper")
    )
    assert workspace.cache_dir(paths, pin_b).is_dir()
    assert (workspace.loop_dir(paths, store.loop_id("req-code", 1)) / "outputs").is_dir()  # evidence stays

    # the storage cap (workspaces, outputs and caches count): the loop stops before building anything
    out = run_loop(root, "anomaly_demo", "req-storage", DeterministicProposer([STOP]), storage_cap_bytes=1)
    assert out["state"] == "halted" and out["final"]["reason"] == "storage_cap"
    assert out["final"]["storage"]["used_bytes"] > 1
    assert not (workspace.loop_dir(paths, out["loop"]) / "workspace").exists()


@pytest.mark.slow
def test_review_test_hook_is_gated_and_never_frozen(
    tmp_path: Path, tmp_path_factory: Any, monkeypatch: Any
) -> None:
    """Re-review #1: `code_root` exists only with FACTORY_EXPERIMENT_TEST_HOOKS=1 (refused otherwise,
    and the CLI has no such option); a loop that ran it is never frozen, even when a trial improved;
    the frozen spec of a normal loop records the code root (S2)."""
    monkeypatch.delenv(TEST_HOOKS_ENV, raising=False)
    root = forecast_project(tmp_path_factory, tmp_path, max_iter=5)
    code = _code_copy(root)
    out = run_loop(root, "forecast_demo", "req-hook", DeterministicProposer([STOP]), code_root=code)
    assert out["state"] == "refused" and out["reason"] == "test_hook_refused"
    assert [e for e in events(root) if "req-hook" in e["entity_id"]] == []
    proc = _cli(root, "run", "forecast_demo", "--request", "req-hook", "--code-root", str(code))
    assert proc.returncode == 2 and "No such option" in proc.stderr
    assert [e for e in events(root) if "req-hook" in e["entity_id"]] == []

    monkeypatch.setenv(TEST_HOOKS_ENV, "1")
    proc = _cli(root, "run", "forecast_demo", "--request", "NOT AN ID", "--code-root", str(code))
    assert proc.returncode == 64 and json.loads(proc.stdout)["reason"] == "request_id"  # option parsed
    hs = [hyp("forecast_demo", {"train.hgb.max_iter": 300}), STOP]
    out = run_loop(root, "forecast_demo", "req-hook", DeterministicProposer(hs), code_root=code)
    decision = of(events(root, out["loop"]), "decision")
    assert [d["outcome"] for d in decision] == ["adopted"]  # a real improvement on dev ...
    assert out["state"] == "halted" and out["final"]["outcome"] == "test_hook_not_frozen"  # ... never frozen
    assert out["final"].get("frozen_ref") is None
    assert not (workspace.loop_dir(FactoryPaths(root), out["loop"]) / "frozen.json").exists()
    with Ledger(FactoryPaths(root).control_db) as led:
        assert led.request_state("req-hook")[0] == "Stopped"
    # an open loop that runs the hook is not resumed without it
    set_stop(root, "1")
    paused = run_loop(root, "forecast_demo", "req-hook-2", DeterministicProposer([STOP]), code_root=code)
    assert paused["state"] == "stopped"
    set_stop(root, "0")
    monkeypatch.delenv(TEST_HOOKS_ENV)
    again = run_loop(root, "forecast_demo", "req-hook-2", DeterministicProposer([STOP]))
    assert again["state"] == "refused" and again["reason"] == "test_hook_refused"


BURN = """
import os, sys, time
child = os.fork()
if child == 0:
    if os.fork() == 0:  # a grandchild, reparented when its parent exits; same session
        with open(sys.argv[1], "w") as fh:
            fh.write(str(os.getpid()))
        n = 0
        while True:
            n += 1
    os._exit(0)
os.waitpid(child, 0)
time.sleep(60)
"""
STRAY = """
import os, sys, time
if os.fork() == 0:
    with open(sys.argv[1], "w") as fh:
        fh.write(str(os.getpid()))
    time.sleep(60)
    os._exit(0)
time.sleep(0.5)
"""


def _gone(pid: int) -> bool:
    try:
        return psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return True


def test_review_cpu_hold_is_enforced_during_the_trial(tmp_path: Path) -> None:
    """Review #4: CPU time is enforced while the run is going on, counting every process of its
    session (a reparented grandchild included); processes left behind by the leader are stopped."""
    env = {"PATH": os.environ.get("PATH", ""), "HOME": os.environ.get("HOME", "")}

    def run(script: str, name: str, cpu_limit: float | None) -> tuple[workspace.BoundedRun, int, float]:
        pid_file = tmp_path / f"{name}.pid"
        t0 = time.monotonic()
        res = workspace.bounded(
            [sys.executable, "-c", script, str(pid_file)],
            cwd=tmp_path,
            env=env,
            log=tmp_path / f"{name}.log",
            timeout=30.0,
            cpu_limit=cpu_limit,
            should_stop=lambda: False,
            on_start=lambda pid, ct: None,
            poll=0.1,
            grace=1.0,
        )
        deadline = time.monotonic() + 5
        while not pid_file.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        return res, int(pid_file.read_text()), time.monotonic() - t0

    res, grandchild, elapsed = run(BURN, "burn", 1.5)
    assert res.cpu_exceeded and not res.timed_out and elapsed < 15
    assert res.cpu_seconds >= 1.5
    assert _gone(grandchild)
    assert workspace.classify(res.exit_code, "", timed_out=False, interrupted=False, cpu_exceeded=True) == (
        "compute_resource",
        False,
    )
    res, stray, _ = run(STRAY, "stray", None)
    assert res.exit_code == 0 and res.strays == 1 and _gone(stray)
