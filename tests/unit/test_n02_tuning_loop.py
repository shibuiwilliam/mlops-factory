"""N02-S1 (ADR-0069): a hypothesis proposes search RANGES inside TUNABLES; anything else is refused BEFORE a
budget is reserved.

The range check is the existing scope check extended (`scope.check` -> `tuning.space.build_space`), so what
is admitted is exactly what the Optuna study can search. Refused, each with its reason code: a bound
outside the TUNABLES range, a param that is not tunable, a human-owned value, a forbidden or acceptance
name, a param of another model, an empty range, a param both fixed and searched, and any range outside a
search loop. The controller test runs a real `ExperimentLoop` (a stand-in trial runner: the hypotheses
are refused before any trial would run) and shows that no trial budget was reserved and no study trial
was drawn. Nothing uses the network.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil
import pytest

from mlops_factory.canonical import digest_json
from mlops_factory.cases import case_module
from mlops_factory.contracts.contracts import DataContract, EvaluationContract, ExperimentContractV2
from mlops_factory.contracts.registry import load_document
from mlops_factory.control.budget import Budget
from mlops_factory.control.ledger import Ledger
from mlops_factory.loops.experiment import proposers, scope, store, workspace
from mlops_factory.loops.experiment.controller import ExperimentConfig, ExperimentLoop
from mlops_factory.loops.experiment.hypothesis import (
    SCHEMA,
    ExperimentHypothesis,
    hypothesis_schema,
    output_schema,
)
from mlops_factory.loops.experiment.proposers import (
    ClaudeProposer,
    DeterministicProposer,
    ProposerContext,
)
from mlops_factory.paths import FactoryPaths
from mlops_factory.pipelines.runner import case_params
from mlops_factory.testing import anomaly_demo as ta
from mlops_factory.tuning.space import build_space, human_owned

REPO = Path(__file__).resolve().parents[2]
CASES = ("anomaly_demo", "forecast_demo")
MODEL = {"anomaly_demo": "iforest", "forecast_demo": "hgb"}
METRIC = {"anomaly_demo": ("average_precision", "increase", 0.02), "forecast_demo": ("mae", "decrease", 1.0)}


def contracts(case: str) -> tuple[ExperimentContractV2, EvaluationContract, DataContract]:
    d = REPO / "contracts" / "cases" / case
    exp = load_document(d / "experiment.v2.yaml")
    ev = load_document(d / "evaluation.yaml")
    data = load_document(d / "data.yaml")
    assert isinstance(exp, ExperimentContractV2)
    assert isinstance(ev, EvaluationContract) and isinstance(data, DataContract)
    return exp, ev, data


def ctx(case: str, *, search: bool = True) -> scope.ScopeContext:
    exp, ev, data = contracts(case)
    return scope.ScopeContext(
        case, exp, ev, data, dict(case_module(case).MODELS), case_params(case), search=search
    )


def hyp(
    case: str, ranges: dict[str, Any], *, params: dict[str, Any] | None = None, **kw: Any
) -> dict[str, Any]:
    metric, direction, effect = METRIC[case]
    return {
        "schema_version": SCHEMA,
        "case": case,
        "model": kw.get("model", MODEL[case]),
        "observation": "aggregate dev metric of the incumbent",
        "change": "search the capacity of the model family",
        "mechanism": "capacity",
        "scope": {"params": params or {}, "ranges": ranges, "paths": list(kw.get("paths", ()))},
        "expected": {"metric": metric, "direction": direction, "min_effect": effect},
        "refute_if": "the paired dev delta CI upper bound is below the predicted minimum effect",
    }


def codes(h: dict[str, Any], c: scope.ScopeContext) -> list[str]:
    return [r.code for r in scope.check(ExperimentHypothesis.model_validate(h), c)]


GOOD = {
    "anomaly_demo": {
        "train.iforest.n_estimators": {"low": 50, "high": 400},
        "train.iforest.max_features": {"low": 0.5},
    },
    "forecast_demo": {
        "train.hgb.max_iter": {"low": 20, "high": 300},
        "train.hgb.learning_rate": {"low": 0.01, "high": 0.3},
        "train.hgb.loss": {"choices": ["squared_error", "absolute_error"]},
    },
}


# ------------------------------------------------------------------ the schema


def test_a_range_is_part_of_the_hypothesis_and_changes_its_identity() -> None:
    a = ExperimentHypothesis.model_validate(hyp("anomaly_demo", GOOD["anomaly_demo"]))
    b = ExperimentHypothesis.model_validate(
        hyp("anomaly_demo", {**GOOD["anomaly_demo"], "train.iforest.n_estimators": {"low": 60, "high": 400}})
    )
    point = ExperimentHypothesis.model_validate(
        {**hyp("anomaly_demo", {}), "scope": {"params": {"train.iforest.n_estimators": 60}}}
    )
    assert a.identity() != b.identity() and a.change_identity() != b.change_identity()
    assert a.ranges_doc()["train.iforest.max_features"] == {"low": 0.5}  # only what was given
    # a hypothesis without ranges keeps the identity it always had (the body has no `ranges` key)
    assert point.identity() == digest_json(
        {"case": "anomaly_demo", "model": "iforest", "params": {"train.iforest.n_estimators": 60}}
    )
    # extra keys and wrong types are refused by the model, so a range is never a free-form dict
    for bad in (
        {"low": "ten"},
        {"low": True},
        {"lo": 1},
        {"choices": "squared_error"},
    ):
        with pytest.raises(ValueError):
            ExperimentHypothesis.model_validate(hyp("anomaly_demo", {"train.iforest.n_estimators": bad}))


def test_only_a_search_loop_may_propose_ranges_in_the_claude_schema_and_prompt() -> None:
    plain = hypothesis_schema()["properties"]["scope"]["properties"]
    search = hypothesis_schema(True)["properties"]["scope"]["properties"]
    assert "ranges" not in plain and "ranges" in search
    assert output_schema()["properties"]["hypothesis"] == hypothesis_schema()
    assert output_schema(True)["properties"]["hypothesis"] == hypothesis_schema(True)
    assert hypothesis_schema(True)["properties"]["scope"]["additionalProperties"] is False  # still closed

    c = ProposerContext(
        loop_id="exploop-x-1",
        case="anomaly_demo",
        model="iforest",
        metric="average_precision",
        metric_direction="maximize",
        better="increase",
        unit="ratio",
        allowed_changes=["IsolationForestのハイパーパラメータ"],
        forbidden_changes=["受入集合の参照"],
        space=scope.space(
            "anomaly_demo", "iforest", case_params("anomaly_demo"), contracts("anomaly_demo")[0]
        ),
        seeds=[0, 1, 2],
        incumbent={"trial": 0, "metric": {"value": 0.5, "low": 0.4, "high": 0.6, "rows": 800}},
        history=[],
        refusals=[],
        remaining={"trials": 3, "wall_seconds": 600, "llm_usd_estimated": 1.0},
        proposals_so_far=0,
    )
    plain_prompt = ClaudeProposer("claude").prompt(c)
    search_prompt = ClaudeProposer("claude").prompt(
        ProposerContext(**{**c.__dict__, "search": True, "trials_per_range": 3})
    )
    assert plain_prompt.startswith(proposers.PROMPT_VERSION + "\n") and "scope.ranges" not in plain_prompt
    assert search_prompt.startswith(proposers.PROMPT_VERSION_SEARCH + "\n")
    assert proposers.PROMPT_VERSION_SEARCH != proposers.PROMPT_VERSION
    for text in ("scope.ranges", "never pick a point", "Optuna", "INSIDE the bounds"):
        assert text in search_prompt, text
    # the proposer sees the tunable bounds, and no human-owned value to range over
    assert "train.iforest.n_estimators" in search_prompt and "alert_rate_cap" not in search_prompt


# ------------------------------------------------------------------ S1: what is admitted


@pytest.mark.parametrize("case", CASES)
def test_ranges_inside_tunables_are_admitted_in_a_search_loop_and_refused_elsewhere(case: str) -> None:
    h = hyp(case, GOOD[case])
    assert codes(h, ctx(case)) == []
    assert codes(h, ctx(case, search=False)) == ["tuning_not_enabled"]
    # the same check builds the study's space: the admitted ranges ARE the space
    exp, _ev, data = contracts(case)
    space = build_space(
        case,
        MODEL[case],
        exp,
        forbidden_columns=data.forbidden_features,
        narrowing=ExperimentHypothesis.model_validate(h).ranges_doc(),
        paths=list(GOOD[case]),
        models=dict(case_module(case).MODELS),
    )
    assert space.paths == list(GOOD[case])
    # fixed values beside ranges are allowed for other params
    other = "train.iforest.max_samples" if case == "anomaly_demo" else "train.hgb.max_leaf_nodes"
    assert codes(hyp(case, GOOD[case], params={other: 32}), ctx(case)) == []


@pytest.mark.parametrize("case", CASES)
def test_the_deterministic_search_names_the_whole_tunable_range_and_nothing_else(case: str) -> None:
    exp, _ev, _data = contracts(case)
    inc = case_params(case)
    pc = ProposerContext(
        loop_id="l",
        case=case,
        model=MODEL[case],
        metric=METRIC[case][0],
        metric_direction="maximize",
        better=METRIC[case][1],
        unit="u",
        allowed_changes=exp.allowed_changes,
        forbidden_changes=[],
        space=scope.space(case, MODEL[case], inc, exp),
        seeds=exp.seeds,
        incumbent={"trial": 0, "metric": {"value": 0.5}},
        history=[],
        refusals=[],
        remaining={},
        proposals_so_far=0,
        search=True,
        trials_per_range=3,
    )
    ans = DeterministicProposer().answer(pc)
    assert ans.action == "propose" and ans.hypothesis is not None
    again = DeterministicProposer().answer(ProposerContext(**{**pc.__dict__, "proposals_so_far": 5}))
    assert again.hypothesis == ans.hypothesis  # the proposer never ends the search: the controller does
    ranges = ans.hypothesis["scope"]["ranges"]
    want = [
        t for t in scope.TUNABLES[case] if t.model == MODEL[case] and t.allowed_change in exp.allowed_changes
    ]
    assert sorted(ranges) == sorted(t.path for t in want)
    for t in want:  # bounds are exactly TUNABLES' (never wider)
        r = ranges[t.path]
        if t.kind == "choice":
            assert r == {"choices": list(t.choices)}
        else:
            assert (r["low"], r["high"]) == (t.low, t.high)
    assert not any(human_owned(p) for p in ranges)
    assert "params" not in ans.hypothesis["scope"] or not ans.hypothesis["scope"]["params"]
    assert codes(ans.hypothesis, ctx(case)) == []


RANGE_REFUSALS: list[tuple[str, str, dict[str, Any], str]] = [
    # (case, why, ranges, expected code)
    (
        "anomaly_demo",
        "below the TUNABLES range",
        {"train.iforest.n_estimators": {"low": 1, "high": 100}},
        "out_of_range",
    ),
    (
        "anomaly_demo",
        "above the TUNABLES range",
        {"train.iforest.n_estimators": {"low": 20, "high": 5000}},
        "out_of_range",
    ),
    ("anomaly_demo", "float above", {"train.iforest.max_features": {"high": 2.0}}, "out_of_range"),
    (
        "forecast_demo",
        "loss not offered",
        {"train.hgb.loss": {"choices": ["squared_error", "huber"]}},
        "out_of_range",
    ),
    (
        "anomaly_demo",
        "alert rate cap is human owned",
        {"train.alert_rate_cap": {"low": 0.1, "high": 0.5}},
        "human_owned",
    ),
    (
        "anomaly_demo",
        "cap status is human owned",
        {"train.alert_rate_cap_status": {"choices": ["approved"]}},
        "human_owned",
    ),
    ("anomaly_demo", "loss assumption", {"train.missed_failure_cost": {"low": 1, "high": 9}}, "human_owned"),
    ("forecast_demo", "a budget", {"budgets.max_trials_per_request": {"low": 1, "high": 99}}, "human_owned"),
    ("anomaly_demo", "a column list", {"features": {"choices": ["Torque [Nm]"]}}, "not_tunable"),
    (
        "anomaly_demo",
        "a param no model reads",
        {"train.iforest.contamination": {"low": 0.01, "high": 0.5}},
        "not_tunable",
    ),
    (
        "anomaly_demo",
        "holdout size",
        {"train.holdout_fraction": {"low": 0.1, "high": 0.3}},
        "acceptance_data",
    ),
    (
        "forecast_demo",
        "forbidden column as a choice",
        {"train.hgb.loss": {"choices": ["casual"]}},
        "forbidden_change",
    ),
    ("anomaly_demo", "empty range", {"train.iforest.n_estimators": {"low": 300, "high": 100}}, "empty_range"),
    (
        "anomaly_demo",
        "choices for a number",
        {"train.iforest.n_estimators": {"choices": [50, 100]}},
        "wrong_type",
    ),
    ("forecast_demo", "bounds for a choice", {"train.hgb.loss": {"low": 0, "high": 1}}, "wrong_type"),
    (
        "anomaly_demo",
        "float for an int",
        {"train.iforest.n_estimators": {"low": 10.5, "high": 100}},
        "wrong_type",
    ),
]


@pytest.mark.parametrize(
    ("case", "why", "ranges", "code"), RANGE_REFUSALS, ids=[r[1] for r in RANGE_REFUSALS]
)
def test_ranges_outside_tunables_or_owned_by_people_are_refused_with_their_code(
    case: str, why: str, ranges: dict[str, Any], code: str
) -> None:
    got = codes(hyp(case, ranges), ctx(case))
    assert code in got, (why, got)
    assert codes(hyp(case, ranges), ctx(case, search=False)) == ["tuning_not_enabled"]


def test_other_ways_a_range_hypothesis_is_out_of_scope() -> None:
    c = ctx("anomaly_demo")
    both = hyp(
        "anomaly_demo",
        {"train.iforest.n_estimators": {"low": 20, "high": 100}},
        params={"train.iforest.n_estimators": 50},
    )
    assert "range_and_value" in codes(both, c)
    # a fixed value next to a range is checked like any fixed value (a human-owned one is refused)
    fixed_owned = hyp("anomaly_demo", GOOD["anomaly_demo"], params={"train.alert_rate_cap": 0.5})
    assert "not_tunable" in codes(fixed_owned, c)
    # another model than the one the range's params configure
    assert "wrong_model" in codes(hyp("anomaly_demo", GOOD["anomaly_demo"], model="robust-distance"), c)
    # a range cannot carry file paths: the loop changes params only
    with_path = hyp(
        "anomaly_demo", GOOD["anomaly_demo"], paths=("contracts/cases/anomaly_demo/evaluation.yaml",)
    )
    assert "evaluation_contract" in codes(with_path, c)
    # the wrong metric / direction are refused as for a point
    wrong = hyp("anomaly_demo", GOOD["anomaly_demo"])
    wrong["expected"]["direction"] = "decrease"
    assert "not_an_improvement" in codes(wrong, c)
    # every problem is reported together, not only the first
    many = hyp(
        "anomaly_demo",
        {
            "train.iforest.n_estimators": {"low": 1, "high": 100},
            "train.alert_rate_cap": {"low": 0.1},
            "features": {"choices": ["x"]},
        },
    )
    assert {"out_of_range", "human_owned", "not_tunable"} <= set(codes(many, c))
    # a contract version that no longer allows the change also removes the params implementing it
    exp, ev, data = contracts("anomaly_demo")
    narrowed = scope.ScopeContext(
        "anomaly_demo",
        exp.model_copy(update={"allowed_changes": [a for a in exp.allowed_changes if a != scope.A_IFOREST]}),
        ev,
        data,
        dict(case_module("anomaly_demo").MODELS),
        case_params("anomaly_demo"),
        search=True,
    )
    assert "not_in_contract" in codes(hyp("anomaly_demo", GOOD["anomaly_demo"]), narrowed)


def test_a_point_hypothesis_is_still_checked_as_before_in_a_search_loop() -> None:
    c = ctx("anomaly_demo")
    point = {**hyp("anomaly_demo", {}), "scope": {"params": {"train.iforest.n_estimators": 200}}}
    assert codes(point, c) == []
    for path, value, want in (
        ("train.iforest.n_estimators", 100_000, "out_of_range"),
        ("train.alert_rate_cap", 0.5, "not_tunable"),
    ):
        bad = {**point, "scope": {"params": {path: value}}}
        assert want in codes(bad, c)
    empty = {**point, "scope": {"params": {}}}
    assert codes(empty, c) == ["no_change"]


# ------------------------------------------------------------------ S1: refused before any budget is reserved


@pytest.fixture(scope="module")
def anomaly_base(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = ta.make_project(tmp_path_factory.mktemp("n02-unit"), n=4000)
    (root / "contracts" / "policy").mkdir(parents=True, exist_ok=True)
    for name in ("budgets.yaml", "operations.yaml"):
        shutil.copy(REPO / "contracts" / "policy" / name, root / "contracts" / "policy" / name)
    return root


def _project(base: Path, tmp_path: Path) -> Path:
    dst = tmp_path / "proj"
    shutil.copytree(base, dst, symlinks=True)
    return dst


def _flat_runner(root: Path) -> Any:
    """A stand-in for the pipeline trial: writes dev predictions of the quality the dev labels allow. Only
    the incumbent's measurement (trial 0) runs in these tests; a refused hypothesis never reaches it."""
    dev = pd.read_parquet(FactoryPaths(root).data / "splits" / "anomaly_demo" / "dev.parquet")
    y = dev["Machine failure"].to_numpy(float)
    calls: list[str] = []

    def runner(ws: Path, case: str, **kw: Any) -> workspace.TrialRun:
        calls.append(kw["log"].name)
        kw["on_start"](os.getpid(), psutil.Process().create_time())
        score = y * 2.0 + np.random.default_rng(7).normal(size=len(y))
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
        kw["log"].write_text("stand-in trial\n")
        return workspace.TrialRun(0, 0.2, 0.2, ran=["train"])

    runner.calls = calls  # type: ignore[attr-defined]
    return runner


def _events(root: Path, loop: str) -> list[dict[str, Any]]:
    with Ledger(FactoryPaths(root).control_db) as led:
        return store.events(led, loop)


def test_a_range_outside_tunables_is_refused_before_any_budget_is_reserved(
    anomaly_base: Path, tmp_path: Path
) -> None:
    root = _project(anomaly_base, tmp_path)
    paths = FactoryPaths(root)
    runner = _flat_runner(root)
    hs = [
        hyp("anomaly_demo", {"train.iforest.n_estimators": {"low": 1, "high": 100_000}}),
        hyp("anomaly_demo", {"train.alert_rate_cap": {"low": 0.1, "high": 0.9}}),
        hyp(
            "anomaly_demo",
            {"train.iforest.n_estimators": {"low": 20, "high": 100}},
            paths=(".factory/operator/x",),
        ),
        hyp("anomaly_demo", GOOD["anomaly_demo"]),  # in scope, but the loop stops after 3 refusals in a row
    ]
    cfg = ExperimentConfig(case="anomaly_demo", request="req-s1", profile="standard", tuning=True)
    out = ExperimentLoop(root, cfg, DeterministicProposer(hs), runner=runner).run()
    assert out["state"] == "kept" and out["final"]["reason"] == "proposals_refused"
    assert out["proposals"] == 3 and out["refused_proposals"] == 3  # the 4th was never asked for
    assert [t["trial"] for t in out["trials"]] == [0]
    evs = _events(root, out["loop"])
    refused = [[r["code"] for r in e["detail"]["refusals"]] for e in evs if e["kind"] == "proposal_refused"]
    assert set(refused[0]) == {"out_of_range"}  # both bounds are outside
    assert "human_owned" in refused[1]
    assert "acceptance_data" in refused[2]  # scope.paths is never allowed, with its category
    assert not [e for e in evs if e["kind"] in ("range_admitted", "tuning_trial")]
    # nothing was reserved for them: only the incumbent's measurement ran, and no trial was counted
    with Ledger(paths.control_db) as led:
        keys = [r["idempotency_key"] for r in led.conn.execute("SELECT idempotency_key FROM reservations")]
        used, _ = Budget(led).usage("request:req-s1")
    assert keys == [f"{out['loop']}:t0:a1"]
    assert used.get("trials", 0.0) == 0.0
    assert runner.calls == ["trial-0-a1.log"]
    # and the study was never asked for a point: it holds no trial of this request
    db = paths.factory / "tuning" / "anomaly_demo.db"
    if db.exists():
        from mlops_factory.tuning.study import pickle_free

        assert pickle_free(db)
        import sqlite3

        con = sqlite3.connect(db)
        try:
            assert con.execute("SELECT count(*) FROM trials").fetchone()[0] == 0
        finally:
            con.close()


def test_ranges_are_refused_in_a_loop_that_is_not_a_search(anomaly_base: Path, tmp_path: Path) -> None:
    root = _project(anomaly_base, tmp_path)
    runner = _flat_runner(root)
    cfg = ExperimentConfig(case="anomaly_demo", request="req-plain", profile="standard")  # tuning off
    out = ExperimentLoop(
        root, cfg, DeterministicProposer([hyp("anomaly_demo", GOOD["anomaly_demo"])] * 3), runner=runner
    ).run()
    assert out["state"] == "kept" and out["final"]["reason"] == "proposals_refused"
    refused = [e["detail"]["refusals"] for e in _events(root, out["loop"]) if e["kind"] == "proposal_refused"]
    assert [[r["code"] for r in x] for x in refused] == [["tuning_not_enabled"]] * 3
    with Ledger(FactoryPaths(root).control_db) as led:
        assert Budget(led).usage("request:req-plain")[0].get("trials", 0.0) == 0.0
    assert not (FactoryPaths(root).factory / "tuning").exists()  # no study was opened


def test_a_search_loop_needs_a_sound_v2_contract_and_refuses_to_start_without_one(
    anomaly_base: Path, tmp_path: Path
) -> None:
    root = _project(anomaly_base, tmp_path)
    (root / "contracts" / "cases" / "anomaly_demo" / "experiment.v2.yaml").unlink()
    cfg = ExperimentConfig(case="anomaly_demo", request="req-nov2", profile="lite", tuning=True)
    out = ExperimentLoop(root, cfg, DeterministicProposer(), runner=_flat_runner(root)).run()
    assert out["state"] == "refused" and out["reason"] == "tuning_contract" and out["exit_code"] == 64
    with Ledger(FactoryPaths(root).control_db) as led:
        assert not led.conn.execute("SELECT 1 FROM reservations").fetchall()  # refused before any budget
    bad = ExperimentConfig(
        case="anomaly_demo", request="req-k0", profile="lite", tuning=True, trials_per_range=0
    )
    out = ExperimentLoop(root, bad, DeterministicProposer(), runner=_flat_runner(root)).run()
    assert out["state"] == "refused" and out["reason"] == "tuning_config"


def test_the_search_code_is_pinned_with_the_in_process_code() -> None:
    files = {
        p.relative_to(workspace.package_root()).as_posix()
        for p in workspace.in_process_files(workspace.package_root(), "anomaly_demo")
    }
    assert {"tuning/study.py", "tuning/space.py", "tuning/objective.py", "orchestration/tuning.py"} <= files
    assert "loops/experiment/searching.py" in files
