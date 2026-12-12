"""N01 (ADR-0069): the search space, the dev-only objective and the profile-bound trial cap.

S1  the space is built from TUNABLES; human-owned values, forbidden / target / label / id columns and
    ranges outside TUNABLES are refused, each with a reason code
S2  the objective cannot touch acceptance data; its value is the evaluator's recomputation of the dev
    primary metric (never a reported number); the trial cap comes from the profile
No model is trained here: predictions are small synthetic arrays written the way the experiment loop
stores them. Nothing uses the network.
"""

from __future__ import annotations

import ast
import json
import shutil
import sqlite3
import time
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.metrics import average_precision_score

from mlops_factory.canonical import digest_file
from mlops_factory.contracts.contracts import DataContract, EvaluationContract, ExperimentContractV2
from mlops_factory.contracts.registry import load_document
from mlops_factory.loops.experiment import devcompare, scope
from mlops_factory.loops.experiment.devcompare import DevTruth
from mlops_factory.paths import FactoryPaths
from mlops_factory.profiles import PROFILES, get_profile
from mlops_factory.tuning import result as result_mod
from mlops_factory.tuning import space as sp
from mlops_factory.tuning.objective import (
    AcceptanceAccessError,
    DevOnlyObjective,
    DevPrediction,
    ObjectiveRefusal,
    run_next_trial,
)
from mlops_factory.tuning.space import SpaceRefusal, build_space
from mlops_factory.tuning.study import StudyRefusal, TrialRecord, TuningStudy

REPO = Path(__file__).resolve().parents[2]
CASES = tuple(scope.TUNABLES)


def contracts(case: str) -> tuple[ExperimentContractV2, EvaluationContract, DataContract]:
    d = REPO / "contracts" / "cases" / case
    exp = load_document(d / "experiment.v2.yaml")
    ev = load_document(d / "evaluation.yaml")
    data = load_document(d / "data.yaml")
    assert isinstance(exp, ExperimentContractV2)
    assert isinstance(ev, EvaluationContract) and isinstance(data, DataContract)
    return exp, ev, data


DIGEST = "sha256:" + "e" * 64


def sealed(study: TuningStudy, value: float) -> Any:
    """A sealed result as DevOnlyObjective mints it (these tests tell values without an evaluation)."""
    return result_mod._mint(
        case=study.case,
        metric=study.metric,
        direction=study.direction,
        value=value,
        rows=1,
        prediction_digest=DIGEST,
        split_digest=DIGEST,
        space_digest=study.space.digest,
    )


def open_study(
    paths: FactoryPaths,
    *,
    experiment: ExperimentContractV2,
    evaluation: EvaluationContract,
    space: sp.SearchSpace,
    profile: Any,
    request_id: str = "req-1",
    **kw: Any,
) -> TuningStudy:
    _, _, data = contracts(experiment.case)
    return TuningStudy.open(
        paths,
        experiment=experiment,
        evaluation=evaluation,
        data=data,
        space=space,
        profile=profile,
        request_id=request_id,
        **kw,
    )


def model_of(case: str) -> str:
    return str(scope.TUNABLES[case][0].model)


def refusal_codes(case: str, model: str, **kw: Any) -> list[str]:
    exp, _, data = contracts(case)
    kw.setdefault("forbidden_columns", data.forbidden_features)
    with pytest.raises(SpaceRefusal) as ei:
        build_space(case, model, exp, **kw)
    return list(ei.value.codes)


# ------------------------------------------------------------------ S1: the space


@pytest.mark.parametrize("case", CASES)
def test_space_is_the_tunables_of_the_model_and_nothing_else(case: str) -> None:
    exp, _, data = contracts(case)
    allowed = set(exp.allowed_changes)
    for model in sorted({t.model for t in scope.TUNABLES[case]}):
        want = [t for t in scope.TUNABLES[case] if t.model == model and t.allowed_change in allowed]
        if not want:
            continue
        space = build_space(case, model, exp, forbidden_columns=data.forbidden_features)
        assert space.paths == [t.path for t in want]
        for d, t in zip(space.dimensions, want, strict=True):
            assert d.kind == t.kind
            if t.kind == "choice":
                assert d.choices == t.choices
            else:
                assert (d.low, d.high) == (t.low, t.high)
        # each dimension's two bounds and every choice are admitted by the loop's own range check
        for d, t in zip(space.dimensions, want, strict=True):
            for v in [d.low, d.high] if t.kind != "choice" else list(d.choices):
                assert t.problem(v) is None
        assert space.seeds == tuple(exp.seeds)


def test_space_digest_is_stable_and_changes_with_the_space() -> None:
    exp, _, _ = contracts("forecast_demo")
    a = build_space("forecast_demo", "hgb", exp)
    assert a.digest == build_space("forecast_demo", "hgb", exp).digest
    narrowed = build_space(
        "forecast_demo", "hgb", exp, narrowing={"train.hgb.max_iter": {"low": 50, "high": 400}}
    )
    assert narrowed.digest != a.digest
    assert a.digest.startswith("sha256:") and len(a.digest) == 71


HUMAN_OWNED = (
    "train.alert_rate_cap",
    "train.alert_rate_cap_status",
    "train.review_share",
    "train.review_cap_status",
    "train.missed_fraud_cost",
    "train.missed_fraud_cost_status",
    "train.missed_failure_cost",
    "train.ham_fpr_cap",
    "train.ham_fpr_cap_status",
    "evaluation.min_improvement",
    "budgets.lite.max_trials_per_request",
    "business.loss_assumptions",
)


@pytest.mark.parametrize("name", HUMAN_OWNED)
@pytest.mark.parametrize("case", CASES)
def test_every_human_owned_name_is_refused_by_selection_and_by_narrowing(case: str, name: str) -> None:
    model = model_of(case)
    assert refusal_codes(case, model, paths=[name]) == ["human_owned"]
    assert "human_owned" in refusal_codes(case, model, narrowing={name: {"low": 0.0, "high": 1.0}})
    # the refusal is not an accident of the other params: it holds next to valid ones too
    valid = scope.TUNABLES[case][0].path
    assert "human_owned" in refusal_codes(case, model, paths=[valid, name])


@pytest.mark.parametrize("case", CASES)
def test_nothing_of_the_real_params_outside_tunables_can_be_searched(case: str) -> None:
    """Every `train.*` leaf of the case's real params file that TUNABLES does not list (the seed aside)
    is refused: the space cannot be widened by naming a param the loop never allowed."""
    params = yaml.safe_load((REPO / "pipelines" / case / "params.yaml").read_text())
    leaves: list[str] = []

    def walk(prefix: str, node: Any) -> None:
        if isinstance(node, Mapping):
            for k, v in node.items():
                walk(f"{prefix}.{k}", v)
        else:
            leaves.append(prefix)

    walk("train", params["train"])
    tunable = {t.path for t in scope.TUNABLES[case]}
    outside = [p for p in leaves if p not in tunable and p != scope.SEED]
    for path in outside:
        codes = refusal_codes(case, model_of(case), paths=[path])
        assert codes and set(codes) <= {
            "human_owned",
            "not_tunable",
            "forbidden_change",
            "acceptance_data",
        }, path
    # and the owners' values are really named as such, not just "not tunable"
    owned = [p for p in outside if p.rsplit(".", 1)[-1] in sp.HUMAN_OWNED_NAMES]
    for path in owned:
        assert refusal_codes(case, model_of(case), paths=[path]) == ["human_owned"]


@pytest.mark.parametrize(
    ("case", "name"),
    [
        ("anomaly_demo", "train.alert_rate_cap"),
        ("fraud_demo", "train.review_share"),
        ("fraud_demo", "train.missed_fraud_cost"),
        ("nlp_demo", "train.ham_fpr_cap"),
    ],
)
def test_the_real_human_owned_params_exist_and_are_refused(case: str, name: str) -> None:
    """Not a fixture of this test: the values are really in the case's params file."""
    params = yaml.safe_load((REPO / "pipelines" / case / "params.yaml").read_text())
    assert name.removeprefix("train.") in params["train"]
    assert refusal_codes(case, model_of(case), paths=[name]) == ["human_owned"]


def test_tunables_are_never_classified_as_forbidden_acceptance_or_human_owned() -> None:
    for case in CASES:
        _, _, data = contracts(case)
        for t in scope.TUNABLES[case]:
            assert sp.classify_path(t.path, data.forbidden_features) is None, t.path
    assert sp.classify_path(scope.SEED, ()) is None


@pytest.mark.parametrize("case", CASES)
def test_forbidden_target_label_and_id_columns_can_never_enter(case: str) -> None:
    exp, _, data = contracts(case)
    forbidden = data.forbidden_features
    assert forbidden, "the data contract of the case forbids no column: the test would be vacuous"
    model = model_of(case)
    for col in forbidden:
        assert refusal_codes(case, model, paths=[col]) == ["forbidden_change"], col
        assert "forbidden_change" in refusal_codes(case, model, paths=[f"features.{col}"]), col
        assert "forbidden_change" in refusal_codes(case, model, narrowing={col: {"low": 0, "high": 1}}), col
    # a column name as a value of a choice param (the loop's own rule for lagged_inputs / class weights)
    choice = next((t for t in scope.TUNABLES[case] if t.kind == "choice" and t.model == model), None)
    for col in forbidden if choice is not None else ():
        assert choice is not None
        codes = refusal_codes(case, model, narrowing={choice.path: {"choices": [col]}})
        assert codes == ["forbidden_change"], (col, codes)
        # case-insensitively, as the loop's check is
        codes = refusal_codes(case, model, narrowing={choice.path: {"choices": [col.upper()]}})
        assert codes == ["forbidden_change"], (col, codes)
    # the same space is fine without the hostile name
    assert build_space(case, model, exp, forbidden_columns=forbidden).paths


def test_forbidden_columns_come_from_the_data_contract_not_from_a_fixed_list() -> None:
    assert sp.classify_path("train.hgb.customer_secret", ["customer_secret"]) == "forbidden_change"
    assert sp.classify_path("train.hgb.customer_secret", []) is None


def test_acceptance_data_cannot_enter_the_space() -> None:
    for name in (
        "data.acceptance_rows",
        "train.holdout_fraction",
        ".factory/operator/labels",
        "acceptance.parquet",
    ):
        assert "acceptance_data" in refusal_codes("anomaly_demo", "iforest", paths=[name]), name
    codes = refusal_codes(
        "fraud_demo", "hgb", narrowing={"train.hgb.class_weight": {"choices": ["acceptance_labels"]}}
    )
    assert codes == ["acceptance_data"]


@pytest.mark.parametrize(
    ("narrowing", "code"),
    [
        ({"train.hgb.max_iter": {"low": 1}}, "out_of_range"),  # TUNABLES low is 5
        ({"train.hgb.max_iter": {"high": 2001}}, "out_of_range"),
        ({"train.hgb.max_iter": {"low": 4, "high": 100}}, "out_of_range"),
        ({"train.hgb.learning_rate": {"low": 0.0001}}, "out_of_range"),
        ({"train.hgb.learning_rate": {"high": 1.0001}}, "out_of_range"),
        ({"train.hgb.l2_regularization": {"low": -0.5, "high": 1.0}}, "out_of_range"),
        ({"train.hgb.max_iter": {"low": 10.5, "high": 100}}, "wrong_type"),
        ({"train.hgb.max_iter": {"low": True, "high": 100}}, "bad_narrowing"),
        ({"train.hgb.loss": {"choices": ["huber"]}}, "out_of_range"),
        ({"train.hgb.loss": {"choices": ["squared_error", "huber"]}}, "out_of_range"),
        ({"train.hgb.loss": {"low": 0, "high": 1}}, "wrong_type"),
        ({"train.hgb.max_iter": {"choices": [10, 20]}}, "wrong_type"),
        ({"train.hgb.max_iter": {"low": 400, "high": 50}}, "empty_range"),
        ({"train.hgb.loss": {"choices": []}}, "empty_range"),
        ({"train.hgb.loss": {"choices": ["poisson", "poisson"]}}, "bad_narrowing"),
        ({"train.hgb.max_iter": {"low": 5, "surprise": 1}}, "bad_narrowing"),
        ({"train.hgb.learning_rate": {"low": float("inf")}}, "out_of_range"),
        ({"train.hgb.learning_rate": {"high": float("nan")}}, "out_of_range"),
        ({"train.hgb.max_iter": {"low": float("inf")}}, "wrong_type"),
    ],
)
def test_a_narrowed_range_outside_tunables_is_refused(narrowing: dict[str, Any], code: str) -> None:
    assert code in refusal_codes("forecast_demo", "hgb", narrowing=narrowing)


def test_a_narrowed_range_inside_tunables_is_kept_and_may_touch_the_bounds() -> None:
    exp, _, _ = contracts("forecast_demo")
    s = build_space(
        "forecast_demo",
        "hgb",
        exp,
        narrowing={
            "train.hgb.max_iter": {"low": 5, "high": 400},  # the lower bound itself is inside
            "train.hgb.learning_rate": {"low": 0.01, "high": 0.2},
            "train.hgb.loss": {"choices": ["squared_error", "absolute_error"]},
            "train.hgb.l2_regularization": {"high": 50},  # one bound only: the other stays TUNABLES'
        },
    )
    by = {d.path: d for d in s.dimensions}
    assert (by["train.hgb.max_iter"].low, by["train.hgb.max_iter"].high) == (5, 400)
    assert isinstance(by["train.hgb.max_iter"].low, int)
    assert (by["train.hgb.learning_rate"].low, by["train.hgb.learning_rate"].high) == (0.01, 0.2)
    assert by["train.hgb.loss"].choices == ("squared_error", "absolute_error")
    assert (by["train.hgb.l2_regularization"].low, by["train.hgb.l2_regularization"].high) == (0.0, 50.0)
    # untouched params keep the full TUNABLES range
    t = scope.tunables("forecast_demo")["train.hgb.max_leaf_nodes"]
    assert (by["train.hgb.max_leaf_nodes"].low, by["train.hgb.max_leaf_nodes"].high) == (t.low, t.high)


def test_every_problem_is_reported_together() -> None:
    codes = refusal_codes(
        "forecast_demo",
        "hgb",
        narrowing={
            "train.hgb.max_iter": {"low": 1},
            "train.alert_rate_cap": {"low": 0.0},
            "train.hgb.loss": {"choices": ["huber"]},
        },
        paths=["train.hgb.max_iter", "train.hgb.loss"],
    )
    assert sorted(codes) == ["human_owned", "out_of_range", "out_of_range"]


def test_a_narrowing_for_a_param_that_is_not_in_the_space_is_refused() -> None:
    codes = refusal_codes(
        "forecast_demo",
        "hgb",
        paths=["train.hgb.max_iter"],
        narrowing={"train.hgb.learning_rate": {"low": 0.01, "high": 0.1}},
    )
    assert codes == ["not_selected"]


def test_a_param_of_another_model_or_not_allowed_by_the_contract_is_refused() -> None:
    assert refusal_codes("nlp_demo", "tfidf", paths=["train.minilm.C"]) == ["wrong_model"]
    assert refusal_codes("anomaly_demo", "iforest", paths=["train.hgb.max_iter"]) == ["not_tunable"]
    exp, _, _ = contracts("forecast_demo")
    d = exp.model_dump(mode="json")
    d["allowed_changes"] = [a for a in d["allowed_changes"] if a != scope.F_HGB]
    without = type(exp).model_validate(d)
    with pytest.raises(SpaceRefusal) as ei:
        build_space("forecast_demo", "hgb", without, paths=["train.hgb.max_iter"])
    assert ei.value.codes == ["not_in_contract"]
    with pytest.raises(SpaceRefusal) as ei:  # by default the params the contract no longer allows drop out
        build_space("forecast_demo", "hgb", without)
    assert ei.value.codes == ["empty_space"]
    # a contract id resolves to its model directory key; an unknown model is refused
    assert (
        build_space(
            "forecast_demo", "hgb-lag", exp, models={"hgb": "hgb-lag", "baseline": "seasonal-naive"}
        ).model
        == "hgb"
    )
    with pytest.raises(SpaceRefusal) as ei:
        build_space("forecast_demo", "svm", exp, models={"hgb": "hgb-lag"})
    assert ei.value.codes == ["unknown_model"]
    with pytest.raises(SpaceRefusal) as ei:
        build_space("anomaly_demo", "iforest", exp)
    assert "wrong_case" in ei.value.codes


def test_the_seed_can_only_take_the_contract_seeds() -> None:
    exp, _, _ = contracts("forecast_demo")
    s = build_space("forecast_demo", "hgb", exp, include_seed=True)
    seed = s.dimension(scope.SEED)
    assert seed.kind == "choice" and seed.choices == tuple(exp.seeds)
    narrowed = build_space(
        "forecast_demo", "hgb", exp, include_seed=True, narrowing={scope.SEED: {"choices": [1]}}
    )
    assert narrowed.dimension(scope.SEED).choices == (1,)
    for bad in ([5], [0, 99], [-1], [True], [1.0], ["0"]):
        assert "seed_not_in_contract" in refusal_codes(
            "forecast_demo", "hgb", include_seed=True, narrowing={scope.SEED: {"choices": bad}}
        ), bad
    assert refusal_codes("forecast_demo", "hgb", narrowing={scope.SEED: {"choices": [1]}}) == ["not_selected"]
    assert "wrong_type" in refusal_codes(
        "forecast_demo", "hgb", include_seed=True, narrowing={scope.SEED: {"low": 0, "high": 2}}
    )


def test_scales_follow_the_bounds_not_the_proposer() -> None:
    exp, _, _ = contracts("forecast_demo")
    s = build_space("forecast_demo", "hgb", exp)
    by = {d.path: d for d in s.dimensions}
    assert by["train.hgb.learning_rate"].log is True  # 0.001 .. 1.0 spans 1000x
    assert by["train.hgb.l2_regularization"].log is False  # includes 0
    assert by["train.hgb.max_leaf_nodes"].log is True  # 2 .. 255
    narrow = build_space(
        "forecast_demo", "hgb", exp, narrowing={"train.hgb.learning_rate": {"low": 0.02, "high": 0.2}}
    )
    assert narrow.dimension("train.hgb.learning_rate").log is False


def test_the_space_module_names_no_trial_count_and_imports_no_optuna() -> None:
    tree = ast.parse((REPO / "src" / "mlops_factory" / "tuning" / "space.py").read_text())
    imported = {
        n.module if isinstance(n, ast.ImportFrom) else a.name
        for n in ast.walk(tree)
        if isinstance(n, ast.Import | ast.ImportFrom)
        for a in getattr(n, "names", [])
    }
    assert not {m for m in imported if m and m.split(".")[0] == "optuna"}


# ------------------------------------------------------------------ S2: the objective guard


def anomaly_world(
    tmp_path: Path, *, n: int = 1200, positives: int = 120, seed: int = 0
) -> tuple[FactoryPaths, DevTruth, EvaluationContract, sp.SearchSpace, np.ndarray]:
    root = tmp_path / "proj"
    paths = FactoryPaths(root).ensure()
    rng = np.random.default_rng(seed)
    y = np.zeros(n, dtype=np.int64)
    y[rng.choice(n, positives, replace=False)] = 1
    ids = np.array([f"r{i:05d}" for i in range(n)])
    truth = DevTruth("anomaly_demo", ids, y, None, "sha256:" + "d" * 64)
    exp, ev, data = contracts("anomaly_demo")
    ev = ev.model_copy(update={"ci": ev.ci.model_copy(update={"resamples": 200})})
    space = build_space("anomaly_demo", "iforest", exp, forbidden_columns=data.forbidden_features)
    return paths, truth, ev, space, y


def write_preds(paths: FactoryPaths, rel: str, ids: np.ndarray, scores: np.ndarray) -> DevPrediction:
    f = paths.factory / rel
    f.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"row_id": ids, "score": scores}).to_parquet(f)
    return DevPrediction(rel, digest_file(f))


def point(space: sp.SearchSpace) -> dict[str, Any]:
    return {d.path: (d.choices[0] if d.kind == "choice" else d.low) for d in space.dimensions}


def make_objective(
    paths: FactoryPaths,
    truth: DevTruth,
    ev: EvaluationContract,
    space: sp.SearchSpace,
    evaluate: Any,
    **kw: Any,
) -> DevOnlyObjective:
    exp, _, data = contracts(truth.case if truth.case in CASES else "anomaly_demo")
    return DevOnlyObjective(
        paths=paths,
        experiment=exp,
        evaluation=ev,
        data=data,
        truth=truth,
        space=space,
        evaluate=evaluate,
        **kw,
    )


def test_the_value_is_the_evaluators_recomputation_of_the_dev_primary_metric(tmp_path: Path) -> None:
    paths, truth, ev, space, y = anomaly_world(tmp_path)
    rng = np.random.default_rng(1)
    good = y * 1.0 + rng.normal(0, 0.8, len(y))
    bad = -good
    calls: list[dict[str, Any]] = []

    def evaluate(params: Mapping[str, Any]) -> DevPrediction:
        calls.append(dict(params))
        use = good if params["train.iforest.n_estimators"] >= 100 else bad
        return write_preds(paths, f"tuning/{len(calls)}.parquet", truth.row_ids, use)

    o = make_objective(paths, truth, ev, space, evaluate)
    p = point(space)
    hi = o({**p, "train.iforest.n_estimators": 500})
    lo = o({**p, "train.iforest.n_estimators": 20})
    # recomputed independently from the arrays (not from anything the trial reported)
    assert hi.value == pytest.approx(average_precision_score(y, good), abs=1e-9)
    assert lo.value == pytest.approx(average_precision_score(y, bad), abs=1e-9)
    assert hi.value > lo.value
    assert (hi.metric, hi.direction, hi.split, hi.source) == (
        "average_precision",
        "maximize",
        "dev_validation",
        "evaluator_recomputation",
    )
    assert hi.rows == len(y) and hi.ci_low is not None and hi.ci_low <= hi.value <= hi.ci_high  # type: ignore[operator]
    assert hi.split_digest == truth.split_digest
    # the evaluator's own number for these arrays is the objective value
    scores = devcompare.load_scores(paths, {"ref": "tuning/1.parquet", "digest": hi.prediction_digest}, truth)
    assert hi.value == devcompare.measure(ev, truth, scores, seed=0, label="tuning-objective")["value"]


@pytest.mark.parametrize("claim", [0.99, {"value": 0.99}, (0.99, "ok"), None, "0.99", 1])
def test_a_self_reported_number_is_never_a_value(tmp_path: Path, claim: Any) -> None:
    paths, truth, ev, space, _ = anomaly_world(tmp_path)
    o = make_objective(paths, truth, ev, space, lambda params: claim)
    with pytest.raises(ObjectiveRefusal) as ei:
        o(point(space))
    assert ei.value.code == "self_reported_value"


def test_a_tampered_prediction_file_gives_no_value(tmp_path: Path) -> None:
    paths, truth, ev, space, y = anomaly_world(tmp_path)
    pred = write_preds(paths, "tuning/t.parquet", truth.row_ids, y * 1.0)
    # the digest the trial recorded is not the digest of what is on disk
    write_preds(paths, "tuning/t.parquet", truth.row_ids, -y * 1.0)
    o = make_objective(paths, truth, ev, space, lambda p: pred)
    with pytest.raises(ObjectiveRefusal) as ei:
        o(point(space))
    assert ei.value.code == "predictions_not_dev_rows"


def test_predictions_for_other_rows_are_not_dev_predictions_whatever_their_path(tmp_path: Path) -> None:
    paths, truth, ev, space, y = anomaly_world(tmp_path)
    other = np.array([f"h{i:05d}" for i in range(len(y))])  # e.g. holdout rows under an innocent name
    pred = write_preds(paths, "tuning/looks_fine.parquet", other, y * 1.0)
    o = make_objective(paths, truth, ev, space, lambda p: pred)
    with pytest.raises(ObjectiveRefusal) as ei:
        o(point(space))
    assert ei.value.code == "predictions_not_dev_rows"
    # a subset of the dev rows is refused as well: exact coverage is required
    pred2 = write_preds(paths, "tuning/subset.parquet", truth.row_ids[:-1], y[:-1] * 1.0)
    o2 = make_objective(paths, truth, ev, space, lambda p: pred2)
    with pytest.raises(ObjectiveRefusal):
        o2(point(space))


def test_evidence_below_min_samples_gives_no_value_instead_of_a_guess(tmp_path: Path) -> None:
    paths, truth, ev, space, y = anomaly_world(tmp_path, n=400, positives=10)  # contract: 50 positives
    pred = write_preds(paths, "tuning/small.parquet", truth.row_ids, y * 1.0)
    o = make_objective(paths, truth, ev, space, lambda p: pred)
    with pytest.raises(ObjectiveRefusal) as ei:
        o(point(space))
    assert ei.value.code == "evidence_insufficient"


ACCEPTANCE_REFS = (
    "data/splits/anomaly_demo/acceptance.parquet",
    "data/splits/anomaly_demo/acceptance_scores.parquet",
    "data/labels/acceptance/y.parquet",
    "operator/labels.parquet",
    "tuning/holdout_scores.parquet",
    "tuning/ACCEPTANCE.parquet",
    "x/acceptance/p.parquet",
)


@pytest.mark.parametrize("ref", ACCEPTANCE_REFS)
def test_an_acceptance_path_is_refused_before_anything_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ref: str
) -> None:
    paths, truth, ev, space, y = anomaly_world(tmp_path)
    pred = write_preds(paths, ref, truth.row_ids, y * 1.0)  # a real, readable, correct-looking file
    reads: list[Any] = []
    monkeypatch.setattr(devcompare, "load_scores", lambda *a, **k: reads.append(a))
    o = make_objective(paths, truth, ev, space, lambda p: pred)
    with pytest.raises(AcceptanceAccessError) as ei:
        o(point(space))
    assert ei.value.code == "acceptance_data"
    assert reads == [], "the acceptance file was opened"


@pytest.mark.parametrize("ref", ["../outside.parquet", "/etc/passwd", "tuning/../../outside.parquet"])
def test_a_reference_outside_the_project_store_is_refused(tmp_path: Path, ref: str) -> None:
    paths, truth, ev, space, _ = anomaly_world(tmp_path)
    o = make_objective(paths, truth, ev, space, lambda p: DevPrediction(ref, "sha256:" + "0" * 64))
    with pytest.raises(AcceptanceAccessError) as ei:
        o(point(space))
    assert ei.value.code == "path_outside_store"


def test_an_acceptance_digest_is_refused_in_params_predictions_and_truth(tmp_path: Path) -> None:
    paths, truth, ev, space, y = anomaly_world(tmp_path)
    acc = "sha256:" + "a" * 64
    pred = write_preds(paths, "tuning/ok_path.parquet", truth.row_ids, y * 1.0)
    # the prediction file's digest is the acceptance digest the caller lists
    o = make_objective(paths, truth, ev, space, lambda p: pred, acceptance_digests=[pred.digest])
    with pytest.raises(AcceptanceAccessError) as ei:
        o(point(space))
    assert ei.value.code == "acceptance_digest"
    # a param value carrying the digest
    o2 = make_objective(paths, truth, ev, space, lambda p: pred, acceptance_digests=[acc])
    with pytest.raises(AcceptanceAccessError) as ei:
        o2({**point(space), "train.iforest.n_estimators": acc})
    assert ei.value.code == "acceptance_digest"
    # the dev truth handed in is itself an acceptance split
    with pytest.raises(AcceptanceAccessError):
        make_objective(
            paths, replace(truth, split_digest=acc), ev, space, lambda p: pred, acceptance_digests=[acc]
        )


def test_params_that_name_acceptance_data_are_refused(tmp_path: Path) -> None:
    paths, truth, ev, space, y = anomaly_world(tmp_path)
    pred = write_preds(paths, "tuning/p.parquet", truth.row_ids, y * 1.0)
    ran: list[Any] = []

    def evaluate(p: Mapping[str, Any]) -> DevPrediction:
        ran.append(p)
        return pred

    o = make_objective(paths, truth, ev, space, evaluate)
    for bad in (
        {**point(space), "train.acceptance_path": "x"},
        {**point(space), "data.holdout": 1},
        {**point(space), "train.iforest.n_estimators": "data/splits/anomaly_demo/acceptance.parquet"},
        {**point(space), "train.iforest.max_features": ["operator/y"]},
    ):
        with pytest.raises(AcceptanceAccessError):
            o(bad)
    assert ran == [], "a trial was evaluated with acceptance params"


def test_params_outside_the_space_are_refused_with_the_reason(tmp_path: Path) -> None:
    paths, truth, ev, space, y = anomaly_world(tmp_path)
    pred = write_preds(paths, "tuning/p.parquet", truth.row_ids, y * 1.0)
    o = make_objective(paths, truth, ev, space, lambda p: pred)
    p = point(space)
    with pytest.raises(ObjectiveRefusal) as ei:
        o({**p, "train.alert_rate_cap": 0.5})  # a human-owned value
    assert ei.value.code == "params_outside_space" and "human_owned" in ei.value.detail
    with pytest.raises(ObjectiveRefusal) as ei:
        o({**p, "train.iforest.n_estimators": 5000})  # outside the range
    assert "out_of_range" in ei.value.detail
    missing = {k: v for k, v in p.items() if k != "train.iforest.max_samples"}
    with pytest.raises(ObjectiveRefusal) as ei:
        o(missing)
    assert "missing_param" in ei.value.detail


def test_the_case_of_truth_contract_and_space_must_agree(tmp_path: Path) -> None:
    paths, truth, ev, space, _ = anomaly_world(tmp_path)
    with pytest.raises(ObjectiveRefusal) as ei:
        make_objective(paths, replace(truth, case="forecast_demo"), ev, space, lambda p: None)
    assert ei.value.code == "wrong_case"


def test_run_next_trial_tells_the_study_and_fails_the_trial_on_acceptance_access(tmp_path: Path) -> None:
    paths, truth, ev, space, y = anomaly_world(tmp_path)
    exp, ev_real, _ = contracts("anomaly_demo")
    good = write_preds(paths, "tuning/g.parquet", truth.row_ids, y * 1.0)
    bad = write_preds(paths, "tuning/acceptance_x.parquet", truth.row_ids, y * 1.0)
    mode = {"ref": good}
    o = make_objective(paths, truth, ev, space, lambda p: mode["ref"])
    with open_study(paths, experiment=exp, evaluation=ev_real, space=space, profile="lite") as st:
        r = run_next_trial(st, o)
        assert r is not None and r.value == pytest.approx(1.0)
        mode["ref"] = bad
        with pytest.raises(AcceptanceAccessError):
            run_next_trial(st, o)
        recs = st.trial_records()
        assert [(x.state, x.outcome_reason) for x in recs] == [
            ("complete", None),
            ("failed", "acceptance_access"),
        ]
        assert recs[0].value == pytest.approx(1.0)
        # an objective of another case (or search space) is not this study's, whatever its metric
        fexp, fev, fdata = contracts("fraud_demo")
        fspace = build_space("fraud_demo", "hgb", fexp, forbidden_columns=fdata.forbidden_features)
        with open_study(
            FactoryPaths(tmp_path / "fraud_demo"),
            experiment=fexp,
            evaluation=fev,
            space=fspace,
            profile="lite",
        ) as fst:
            with pytest.raises(ObjectiveRefusal) as ei:
                run_next_trial(fst, o)
            assert ei.value.code == "objective_mismatch"
            assert fst.asked() == 0  # nothing was asked for the wrong objective
        # an evidence problem fails the trial with its code and returns no value
        mode["ref"] = DevPrediction("tuning/missing.parquet", "sha256:" + "0" * 64)
        assert run_next_trial(st, o) is None
        assert st.trial_records()[-1].outcome_reason == "predictions_not_dev_rows"
        with pytest.raises(StudyRefusal) as ei2:  # the cap (lite: 3) is spent: 3 trials were asked
            st.ask()
        assert ei2.value.code == "trial_cap_reached"


# ------------------------------------------------------------------ S2: the cap comes from the profile


def run_to_cap(study: TuningStudy, limit: int = 50) -> int:
    told = 0
    for _ in range(limit):
        try:
            t = study.ask()
        except StudyRefusal as exc:
            assert exc.code == "trial_cap_reached"
            return told
        study.tell(t.number, sealed(study, float(told)))
        told += 1  # noqa: SIM113 - a count of told trials, not a loop index
    raise AssertionError("no cap")


@pytest.mark.parametrize(("profile", "cap"), [("lite", 3), ("standard", 8), ("extended", 12)])
def test_the_trial_cap_is_the_profiles_max_trials_per_request(tmp_path: Path, profile: str, cap: int) -> None:
    assert get_profile(profile).max_trials_per_request == cap  # the existing caps are unchanged
    exp, ev, data = contracts("forecast_demo")
    space = build_space("forecast_demo", "hgb", exp, forbidden_columns=data.forbidden_features)
    with open_study(
        FactoryPaths(tmp_path), experiment=exp, evaluation=ev, space=space, profile=profile
    ) as st:
        assert st.cap == cap
        assert run_to_cap(st) == cap
        assert st.asked() == cap
        with pytest.raises(StudyRefusal) as ei:
            st.ask()
        assert ei.value.code == "trial_cap_reached"
        assert len(st.trial_records()) == cap  # the refused ask created nothing


def test_the_cap_is_read_from_the_profile_object_not_from_a_number_in_the_study(tmp_path: Path) -> None:
    exp, ev, data = contracts("forecast_demo")
    space = build_space("forecast_demo", "hgb", exp, forbidden_columns=data.forbidden_features)
    five = replace(PROFILES["standard"], max_trials_per_request=5)  # the contract allows 8 here
    with open_study(
        FactoryPaths(tmp_path / "a"), experiment=exp, evaluation=ev, space=space, profile=five
    ) as st:
        assert st.cap == 5 and run_to_cap(st) == 5
    # a contract that allows more than the profile cannot raise the cap; one that allows less lowers it
    d = exp.model_dump(mode="json")
    d["budgets"]["lite"]["max_trials_per_request"] = 99
    roomy = type(exp).model_validate(d)
    with open_study(
        FactoryPaths(tmp_path / "b"), experiment=roomy, evaluation=ev, space=space, profile="lite"
    ) as st:
        assert st.cap == 3 and run_to_cap(st) == 3
    d["budgets"]["lite"]["max_trials_per_request"] = 2
    tight = type(exp).model_validate(d)
    with open_study(
        FactoryPaths(tmp_path / "c"), experiment=tight, evaluation=ev, space=space, profile="lite"
    ) as st:
        assert st.cap == 2 and run_to_cap(st) == 2


def test_failed_and_cancelled_trials_use_up_the_cap_too(tmp_path: Path) -> None:
    exp, ev, data = contracts("forecast_demo")
    space = build_space("forecast_demo", "hgb", exp, forbidden_columns=data.forbidden_features)
    with open_study(FactoryPaths(tmp_path), experiment=exp, evaluation=ev, space=space, profile="lite") as st:
        for outcome in ("failed", "cancelled", "failed"):
            getattr(st, {"failed": "fail", "cancelled": "cancel"}[outcome])(st.ask().number, "boom")
        with pytest.raises(StudyRefusal) as ei:
            st.ask()
        assert ei.value.code == "trial_cap_reached"
        assert [r.state for r in st.trial_records()] == ["failed", "cancelled", "failed"]


def test_a_second_ask_while_a_trial_is_outstanding_is_refused_because_parallelism_is_one(
    tmp_path: Path,
) -> None:
    exp, ev, data = contracts("forecast_demo")
    space = build_space("forecast_demo", "hgb", exp, forbidden_columns=data.forbidden_features)
    with open_study(
        FactoryPaths(tmp_path), experiment=exp, evaluation=ev, space=space, profile="standard"
    ) as st:
        t = st.ask()
        with pytest.raises(StudyRefusal) as ei:
            st.ask()
        assert ei.value.code == "trial_outstanding"
        again = st.outstanding()
        assert again is not None and again.number == t.number and again.params == t.params and again.resumed
        assert st.parallelism == 1


def test_the_study_follows_the_contract_tuning_section(tmp_path: Path) -> None:
    for case in CASES:
        exp, ev, data = contracts(case)
        # direction and metric are those of the case's primary metric, not a choice of the caller
        model = next(
            m for m in sorted({t.model for t in scope.TUNABLES[case]}) if build_ok(case, m, exp, data)
        )
        space = build_space(case, model, exp, forbidden_columns=data.forbidden_features)
        with open_study(
            FactoryPaths(tmp_path / case), experiment=exp, evaluation=ev, space=space, profile="lite"
        ) as st:
            assert (st.metric, st.direction) == (ev.primary_metric.name, ev.primary_metric.direction)
            assert st.parallelism == 1
    # a contract whose objective is not the evaluation contract's primary metric is refused
    exp, ev, data = contracts("forecast_demo")
    d = exp.model_dump(mode="json")
    d["tuning"]["objective"]["direction"] = "maximize"
    wrong = type(exp).model_validate(d)
    space = build_space("forecast_demo", "hgb", exp)
    with pytest.raises(StudyRefusal) as ei:
        open_study(FactoryPaths(tmp_path / "w"), experiment=wrong, evaluation=ev, space=space, profile="lite")
    assert ei.value.code == "tuning_contract"


def build_ok(case: str, model: str, exp: ExperimentContractV2, data: DataContract) -> bool:
    try:
        build_space(case, model, exp, forbidden_columns=data.forbidden_features)
    except SpaceRefusal:
        return False
    return True


def test_a_pruner_is_only_for_iterative_models_and_never_by_the_callers_choice(tmp_path: Path) -> None:
    exp, ev, data = contracts("forecast_demo")
    space = build_space("forecast_demo", "hgb", exp, forbidden_columns=data.forbidden_features)
    with open_study(
        FactoryPaths(tmp_path / "a"), experiment=exp, evaluation=ev, space=space, profile="lite"
    ) as st:
        assert st.pruner == "none"
        t = st.ask()
        with pytest.raises(StudyRefusal) as ei:
            st.report(t.number, 0, 1.0)
        assert ei.value.code == "pruner_not_allowed"
        assert st.should_prune(t.number) is False
    with pytest.raises(StudyRefusal) as ei:
        open_study(
            FactoryPaths(tmp_path / "b"),
            experiment=exp,
            evaluation=ev,
            space=space,
            profile="lite",
            pruner="median",
        )
    assert ei.value.code == "pruner_not_allowed"
    vexp, vev, vdata = contracts("vision_demo")
    vspace = build_space("vision_demo", "cnn", vexp, forbidden_columns=vdata.forbidden_features)
    with open_study(
        FactoryPaths(tmp_path / "c"), experiment=vexp, evaluation=vev, space=vspace, profile="standard"
    ) as st:
        assert st.pruner == "median"
    # the contract says none for vision: the caller cannot turn one on
    d = vexp.model_dump(mode="json")
    d["tuning"]["pruner"] = "none"
    vnone = type(vexp).model_validate(d)
    with pytest.raises(StudyRefusal) as ei:
        open_study(
            FactoryPaths(tmp_path / "d"),
            experiment=vnone,
            evaluation=vev,
            space=vspace,
            profile="standard",
            pruner="median",
        )
    assert ei.value.code == "pruner_not_allowed"


def test_the_median_pruner_prunes_a_clearly_worse_trial_only_after_startup(tmp_path: Path) -> None:
    vexp, vev, vdata = contracts("vision_demo")
    vspace = build_space("vision_demo", "cnn", vexp, forbidden_columns=vdata.forbidden_features)
    with open_study(
        FactoryPaths(tmp_path), experiment=vexp, evaluation=vev, space=vspace, profile="standard"
    ) as st:
        assert st.direction == "maximize"
        for _ in range(st.n_startup):  # completed trials with an intermediate value of 0.9 each
            t = st.ask()
            st.report(t.number, 0, 0.9)
            st.tell(t.number, sealed(st, 0.9))
        t = st.ask()
        st.report(t.number, 0, 0.1)
        assert st.should_prune(t.number) is True
        st.prune(t.number)
        recs = st.trial_records()
        assert recs[-1].state == "pruned" and recs[-1].value is None
        assert all(r.state == "complete" for r in recs[:-1])
        t2 = st.ask()
        st.report(t2.number, 0, 0.95)
        assert st.should_prune(t2.number) is False


# ------------------------------------------------------------------ follow-up: a forged space is refused


def forged_forecast_space() -> sp.SearchSpace:
    """The reviewer's PoC: a human-owned value and absurd bounds, a space no contract produces."""
    return sp.SearchSpace(
        case="forecast_demo",
        model="hgb",
        dimensions=(
            sp.Dimension(path="train.alert_rate_cap", model="hgb", kind="float", low=0.0, high=1.0),
            sp.Dimension(path="train.hgb.learning_rate", model="hgb", kind="float", low=1e-9, high=1e9),
        ),
        seeds=(0, 1, 2),
    )


def test_a_forged_search_space_is_refused_by_open_and_by_the_objective(tmp_path: Path) -> None:
    exp, ev, data = contracts("forecast_demo")
    forged = forged_forecast_space()
    with pytest.raises(StudyRefusal) as ei:
        open_study(FactoryPaths(tmp_path), experiment=exp, evaluation=ev, space=forged, profile="lite")
    assert ei.value.code == "forged_space"
    assert not (tmp_path / ".factory" / "tuning" / "forecast_demo.db").exists()  # nothing was created for it
    # also when it is a valid space with its bounds edited after the fact, or a recipe that lies
    real = build_space("forecast_demo", "hgb", exp, forbidden_columns=data.forbidden_features)
    d = real.model_dump(mode="json")
    d["dimensions"][1]["low"] = 1e-9
    d["dimensions"][1]["high"] = 1e9
    for doc in (
        d,
        {**real.model_dump(mode="json"), "recipe": {"narrowing": {"train.alert_rate_cap": {"low": 0}}}},
    ):
        with pytest.raises(StudyRefusal) as ei:
            open_study(
                FactoryPaths(tmp_path),
                experiment=exp,
                evaluation=ev,
                space=sp.SearchSpace.model_validate(doc),
                profile="lite",
            )
        assert ei.value.code == "forged_space"
    # a narrowed space whose dimensions were widened afterwards (digest no longer the recipe's)
    narrow = build_space(
        "forecast_demo", "hgb", exp, narrowing={"train.hgb.max_iter": {"low": 50, "high": 100}}
    )
    wide = narrow.model_dump(mode="json")
    wide["dimensions"][0]["high"] = 2000
    with pytest.raises(StudyRefusal) as ei:
        open_study(
            FactoryPaths(tmp_path),
            experiment=exp,
            evaluation=ev,
            space=sp.SearchSpace.model_validate(wide),
            profile="lite",
        )
    assert ei.value.code == "forged_space"
    # the objective re-validates too
    paths, truth, aev, aspace, _ = anomaly_world(tmp_path / "w")
    bad = aspace.model_dump(mode="json")
    bad["dimensions"][0]["high"] = 10**9
    with pytest.raises(ObjectiveRefusal) as oi:
        make_objective(paths, truth, aev, sp.SearchSpace.model_validate(bad), lambda p: None)
    assert oi.value.code == "forged_space"


def test_a_space_from_json_or_another_contract_is_accepted_only_if_the_contract_would_build_it(
    tmp_path: Path,
) -> None:
    exp, ev, data = contracts("forecast_demo")
    space = build_space(
        "forecast_demo",
        "hgb",
        exp,
        forbidden_columns=data.forbidden_features,
        narrowing={"train.hgb.max_iter": {"low": 50, "high": 100}},
        include_seed=True,
    )
    again = sp.SearchSpace.model_validate_json(space.model_dump_json())
    assert again.digest == space.digest
    with open_study(
        FactoryPaths(tmp_path / "a"), experiment=exp, evaluation=ev, space=again, profile="lite"
    ) as st:
        assert st.space == space  # the study works on the rebuilt, trusted space
    # built under a contract with other seeds: refused under this one (and the other way round)
    d = exp.model_dump(mode="json")
    d["seeds"] = [0, 1]
    other = type(exp).model_validate(d)
    other_space = build_space("forecast_demo", "hgb", other, include_seed=True)
    with pytest.raises(StudyRefusal) as ei:
        open_study(
            FactoryPaths(tmp_path / "b"), experiment=exp, evaluation=ev, space=other_space, profile="lite"
        )
    assert ei.value.code == "forged_space"
    # a space that carries seeds the contract does not have
    wrong_seeds = sp.SearchSpace.model_validate({**space.model_dump(mode="json"), "seeds": [0, 1, 2, 9]})
    with pytest.raises(StudyRefusal) as ei:
        open_study(
            FactoryPaths(tmp_path / "c"), experiment=exp, evaluation=ev, space=wrong_seeds, profile="lite"
        )
    assert ei.value.code == "forged_space"


# ------------------------------------------------------------------ follow-up: the cap is per request


def test_request_id_is_required_and_must_be_an_identifier(tmp_path: Path) -> None:
    exp, ev, data = contracts("forecast_demo")
    space = build_space("forecast_demo", "hgb", exp, forbidden_columns=data.forbidden_features)
    with pytest.raises(TypeError):
        TuningStudy.open(  # type: ignore[call-arg]
            FactoryPaths(tmp_path), experiment=exp, evaluation=ev, data=data, space=space, profile="lite"
        )
    bad_ids: list[Any] = [None, "", "Has Space", "UPPER", "a/b", "x" * 200, 7]
    for bad in bad_ids:
        with pytest.raises(StudyRefusal) as ei:
            open_study(
                FactoryPaths(tmp_path),
                experiment=exp,
                evaluation=ev,
                space=space,
                profile="lite",
                request_id=bad,
            )
        assert ei.value.code == "bad_request_id", bad


def narrowings() -> list[dict[str, Any]]:
    return [
        {"train.hgb.max_iter": {"low": 5, "high": 100}},
        {"train.hgb.max_iter": {"low": 101, "high": 200}},
        {"train.hgb.max_iter": {"low": 201, "high": 300}},
        {"train.hgb.max_iter": {"low": 301, "high": 400}},
    ]


def test_the_cap_counts_every_study_of_a_request_whatever_the_narrowing(tmp_path: Path) -> None:
    exp, ev, data = contracts("forecast_demo")
    asked = 0
    for n in narrowings():
        space = build_space(
            "forecast_demo", "hgb", exp, forbidden_columns=data.forbidden_features, narrowing=n
        )
        with open_study(
            FactoryPaths(tmp_path), experiment=exp, evaluation=ev, space=space, profile="lite"
        ) as st:
            assert st.request_asked() == asked
            while True:
                try:
                    t = st.ask()
                except StudyRefusal as exc:
                    assert exc.code == "trial_cap_reached"
                    break
                st.tell(t.number, sealed(st, 1.0))
                asked += 1
            assert st.request_asked() == asked
    assert asked == 3  # the lite cap, not 4 x 3
    # the studies are separate (distinct names) but one request
    con = sqlite3.connect(tmp_path / ".factory" / "tuning" / "forecast_demo.db")
    assert con.execute("SELECT COUNT(*) FROM studies").fetchone()[0] == 4
    con.close()


def test_two_requests_have_independent_caps(tmp_path: Path) -> None:
    exp, ev, data = contracts("forecast_demo")
    space = build_space("forecast_demo", "hgb", exp, forbidden_columns=data.forbidden_features)
    for req in ("req-a", "req-b"):
        with open_study(
            FactoryPaths(tmp_path), experiment=exp, evaluation=ev, space=space, profile="lite", request_id=req
        ) as st:
            assert run_to_cap(st) == 3
    with open_study(
        FactoryPaths(tmp_path), experiment=exp, evaluation=ev, space=space, profile="lite", request_id="req-a"
    ) as st:
        assert st.request_asked() == 3  # req-b's trials are not counted against req-a
        with pytest.raises(StudyRefusal) as ei:
            st.ask()
        assert ei.value.code == "trial_cap_reached"


def test_the_ledger_count_holds_the_cap_even_after_the_db_is_deleted(tmp_path: Path) -> None:
    exp, ev, data = contracts("forecast_demo")
    space = build_space("forecast_demo", "hgb", exp, forbidden_columns=data.forbidden_features)
    root = FactoryPaths(tmp_path)
    with open_study(root, experiment=exp, evaluation=ev, space=space, profile="standard") as st:
        for _ in range(5):
            st.tell(st.ask(used_elsewhere=0).number, sealed(st, 1.0))
    shutil.rmtree(tmp_path / ".factory")  # the working store is lost: its own count is 0 again
    with open_study(root, experiment=exp, evaluation=ev, space=space, profile="standard") as st:
        assert st.request_asked() == 0
        with pytest.raises(StudyRefusal) as ei:
            st.ask(used_elsewhere=8)  # the controller's authoritative count: the cap (8) is spent
        assert ei.value.code == "trial_cap_reached"
        assert st.asked() == 0
        t = st.ask(used_elsewhere=5)  # 5 of 8 used: 3 left
        st.tell(t.number, sealed(st, 1.0))
        for _ in range(2):
            st.tell(st.ask(used_elsewhere=5).number, sealed(st, 1.0))
        assert st.request_asked() == 3
        # with no ledger count the DB's own count rules: 5 more fit under the cap of 8, then it is spent
        for _ in range(5):
            st.tell(st.ask().number, sealed(st, 1.0))
        with pytest.raises(StudyRefusal) as ei:
            st.ask()
        assert ei.value.code == "trial_cap_reached" and st.request_asked() == 8
        for bad in (-1, True, 1.5, "3", None):
            with pytest.raises(StudyRefusal) as ei:
                st.ask(used_elsewhere=bad)  # type: ignore[arg-type]
            assert ei.value.code == "bad_value"


# ------------------------------------------------------------------ follow-up: sealed values


def test_a_raw_unsealed_or_edited_value_is_not_a_value(tmp_path: Path) -> None:
    exp, ev, data = contracts("forecast_demo")
    space = build_space("forecast_demo", "hgb", exp, forbidden_columns=data.forbidden_features)
    with open_study(
        FactoryPaths(tmp_path), experiment=exp, evaluation=ev, space=space, profile="standard"
    ) as st:
        t = st.ask()
        for raw in (0.5, 1, float("nan"), None, "failed", {"value": 0.1}):
            with pytest.raises(StudyRefusal) as ei:
                st.tell(t.number, raw)  # type: ignore[arg-type]
            assert ei.value.code == "unsealed_value", raw
        good = sealed(st, 2.0)
        unsealed = good.model_copy(update={"seal": ""})
        edited = good.model_copy(update={"value": 0.0001})  # a better number than the evaluator's
        forged = result_mod.ObjectiveResult(**{**good.model_dump(), "seal": "0" * 64})
        for bad in (unsealed, edited, forged):
            with pytest.raises(StudyRefusal) as ei:
                st.tell(t.number, bad)
            assert ei.value.code == "unsealed_value"
        other_space = good.model_copy(update={"space_digest": "sha256:" + "1" * 64})
        resealed = result_mod._mint(**{**other_space.model_dump(exclude={"seal"})})
        with pytest.raises(StudyRefusal) as ei:
            st.tell(t.number, resealed)
        assert ei.value.code == "objective_mismatch"
        wrong_case = result_mod._mint(**{**good.model_dump(exclude={"seal"}), "case": "fraud_demo"})
        with pytest.raises(StudyRefusal) as ei:
            st.tell(t.number, wrong_case)
        assert ei.value.code == "objective_mismatch"
        assert st.outstanding() is not None  # nothing above told the trial
        st.tell(t.number, good)
        assert st.trial_records()[0].value == 2.0


def test_parallelism_is_a_read_only_constant(tmp_path: Path) -> None:
    exp, ev, data = contracts("forecast_demo")
    space = build_space("forecast_demo", "hgb", exp, forbidden_columns=data.forbidden_features)
    with open_study(FactoryPaths(tmp_path), experiment=exp, evaluation=ev, space=space, profile="lite") as st:
        assert st.parallelism == 1
        with pytest.raises(AttributeError):
            st.parallelism = 4  # type: ignore[misc]
        t = st.ask()
        st.fail(t.number)
        assert st.trial_records()[0].tuning.parallelism == 1


def test_run_next_trial_keeps_both_digests_with_the_trial(tmp_path: Path) -> None:
    paths, truth, ev, space, y = anomaly_world(tmp_path)
    exp, ev_real, _ = contracts("anomaly_demo")
    pred = write_preds(paths, "tuning/g.parquet", truth.row_ids, y * 1.0)
    o = make_objective(paths, truth, ev, space, lambda p: pred)
    with open_study(paths, experiment=exp, evaluation=ev_real, space=space, profile="lite") as st:
        r = run_next_trial(st, o)
        assert r is not None
        rec = st.trial_records()[0]
        assert (rec.prediction_digest, rec.split_digest) == (pred.digest, truth.split_digest)
        assert rec.value == r.value
        # the digests are in the working store too (the trial's user attributes), as JSON
        con = sqlite3.connect(st.db_path)
        attrs = {
            k: json.loads(v) for k, v in con.execute("SELECT key, value_json FROM trial_user_attributes")
        }
        con.close()
        assert attrs["factory.prediction_digest"] == pred.digest
        assert attrs["factory.split_digest"] == truth.split_digest
        assert TrialRecord.model_validate_json(rec.model_dump_json()) == rec


def test_whatever_the_evaluation_does_the_trial_is_never_left_running(tmp_path: Path) -> None:
    paths, truth, ev, space, y = anomaly_world(tmp_path)
    exp, ev_real, _ = contracts("anomaly_demo")
    good = write_preds(paths, "tuning/g.parquet", truth.row_ids, y * 1.0)

    def boom(kind: type[BaseException]) -> Any:
        def evaluate(params: Mapping[str, Any]) -> DevPrediction:
            raise kind("secret-looking detail")

        return evaluate

    with open_study(paths, experiment=exp, evaluation=ev_real, space=space, profile="extended") as st:
        with pytest.raises(RuntimeError):
            run_next_trial(st, make_objective(paths, truth, ev, space, boom(RuntimeError)))
        with pytest.raises(KeyboardInterrupt):
            run_next_trial(st, make_objective(paths, truth, ev, space, boom(KeyboardInterrupt)))
        with pytest.raises(SystemExit):
            run_next_trial(st, make_objective(paths, truth, ev, space, boom(SystemExit)))
        recs = st.trial_records()
        assert [(r.state, r.outcome_reason) for r in recs] == [
            ("failed", "evaluate_error"),
            ("cancelled", "interrupted"),
            ("cancelled", "interrupted"),
        ]
        assert st.outstanding() is None
        assert all("secret" not in (r.outcome_reason or "") for r in recs)
        # a deadline already past: the trial fails without being evaluated
        called: list[Any] = []

        def evaluate(p: Mapping[str, Any]) -> DevPrediction:
            called.append(p)
            return good

        o = make_objective(paths, truth, ev, space, evaluate)
        assert run_next_trial(st, o, deadline=time.monotonic() - 1.0) is None
        assert called == [] and st.trial_records()[-1].outcome_reason == "deadline_exceeded"

        # a deadline passed during the evaluation: the value is discarded
        def slow(p: Mapping[str, Any]) -> DevPrediction:
            time.sleep(0.3)
            return good

        o2 = make_objective(paths, truth, ev, space, slow)
        assert run_next_trial(st, o2, deadline=time.monotonic() + 0.1) is None
        last = st.trial_records()[-1]
        assert (last.state, last.value, last.outcome_reason) == ("failed", None, "deadline_exceeded")
        # within the deadline the same evaluation gives a value
        r = run_next_trial(st, o2, deadline=time.monotonic() + 30)
        assert r is not None and st.trial_records()[-1].state == "complete"


# ------------------------------------------------------------------ follow-up: the prediction reference


@pytest.mark.parametrize(
    "ref",
    [
        "file:///etc/passwd",
        "http://example.com/p.parquet",
        "https://x/p.parquet",
        "%2e%2e/outside.parquet",
        "tuning/%2e%2e/x.parquet",
        "tuning%2Fp.parquet",
        "tuning//p.parquet",
        "//etc/passwd",
        "tuning/p.parquet?x=1",
        "tuning/p.parquet#frag",
        "C:/x/p.parquet",
        "tuning\\p.parquet",
        "~/p.parquet",
        "tuning/p\x00.parquet",
        "tuning/./p.parquet",
    ],
)
def test_url_like_and_encoded_references_are_refused_before_a_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ref: str
) -> None:
    paths, truth, ev, space, y = anomaly_world(tmp_path)
    write_preds(paths, "tuning/p.parquet", truth.row_ids, y * 1.0)
    reads: list[Any] = []
    monkeypatch.setattr(devcompare, "load_scores", lambda *a, **k: reads.append(a))
    o = make_objective(paths, truth, ev, space, lambda p: DevPrediction(ref, "sha256:" + "0" * 64))
    with pytest.raises(AcceptanceAccessError):
        o(point(space))
    assert reads == []


def test_a_symlink_to_acceptance_data_is_refused_before_anything_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths, truth, ev, space, y = anomaly_world(tmp_path)
    holdout = write_preds(paths, "operator/holdout.parquet", truth.row_ids, y * 1.0)  # correct-looking rows
    write_preds(paths, "operator/p2.parquet", truth.row_ids, y * 1.0)
    loops = paths.factory / "loops"
    loops.mkdir()
    (loops / "p.parquet").symlink_to(paths.factory / "operator" / "holdout.parquet")
    (loops / "dir").symlink_to(paths.factory / "operator", target_is_directory=True)
    reads: list[Any] = []
    monkeypatch.setattr(devcompare, "load_scores", lambda *a, **k: reads.append(a))
    for ref in ("loops/p.parquet", "loops/dir/p2.parquet"):
        o = make_objective(paths, truth, ev, space, lambda p, ref=ref: DevPrediction(ref, holdout.digest))
        with pytest.raises(AcceptanceAccessError) as ei:
            o(point(space))
        assert ei.value.code == "symlink_in_ref", ref
    assert reads == [], "the holdout file was read through a symlink"


def test_any_symlink_in_the_reference_is_refused_even_to_a_harmless_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths, truth, ev, space, y = anomaly_world(tmp_path)
    ok = write_preds(paths, "tuning/real.parquet", truth.row_ids, y * 1.0)
    (paths.factory / "tuning" / "alias.parquet").symlink_to(paths.factory / "tuning" / "real.parquet")
    outside = tmp_path / "outside.parquet"
    pd.DataFrame({"row_id": truth.row_ids, "score": y * 1.0}).to_parquet(outside)
    (paths.factory / "tuning" / "out.parquet").symlink_to(outside)
    reads: list[Any] = []
    monkeypatch.setattr(devcompare, "load_scores", lambda *a, **k: reads.append(a))
    for ref in ("tuning/alias.parquet", "tuning/out.parquet"):
        o = make_objective(paths, truth, ev, space, lambda p, ref=ref: DevPrediction(ref, ok.digest))
        with pytest.raises(AcceptanceAccessError) as ei:
            o(point(space))
        assert ei.value.code == "symlink_in_ref"
    assert reads == []
    monkeypatch.undo()
    # the same file by its real path is fine
    o = make_objective(paths, truth, ev, space, lambda p: ok)
    assert o(point(space)).value == pytest.approx(1.0)


# ------------------------------------------------------------------ follow-up: reconstructible sequence


def test_the_sampler_seed_derivation_is_the_documented_one() -> None:
    import hashlib

    from mlops_factory.tuning.study import derive_sampler_seed

    for seed, n in ((0, 0), (0, 5), (2, 11)):
        assert derive_sampler_seed(seed, n) == int(hashlib.sha256(f"{seed}:{n}".encode()).hexdigest()[:8], 16)
    assert len({derive_sampler_seed(0, n) for n in range(50)}) == 50
    assert derive_sampler_seed(0, 3) != derive_sampler_seed(1, 3)


def test_the_parameter_sequence_can_be_rebuilt_from_the_records(tmp_path: Path) -> None:
    from mlops_factory.tuning.study import reproduce_params

    exp, ev, data = contracts("forecast_demo")
    space = build_space("forecast_demo", "hgb", exp, forbidden_columns=data.forbidden_features)
    with open_study(
        FactoryPaths(tmp_path), experiment=exp, evaluation=ev, space=space, profile="extended"
    ) as st:
        for i in range(st.cap):
            t = st.ask()
            if i % 5 == 3:
                st.fail(t.number, "oom")
            elif i % 5 == 4:
                st.cancel(t.number)
            else:
                st.tell(t.number, sealed(st, float((i * 7) % 5)))
        recs = st.trial_records()
        cap = st.cap
    replay = reproduce_params(recs, space, cap=cap)
    assert replay[: len(recs)] == [r.params for r in recs]
    assert len(replay) == len(recs) + 1  # plus the next point, which the cap would refuse to run
    # a tampered value makes the later points diverge: the replay really depends on the recorded outcomes
    changed = [recs[0].model_copy(update={"value": 99.0}), *recs[1:]]
    assert reproduce_params(changed, space, cap=cap)[: len(recs)] != [r.params for r in recs]
    with pytest.raises(ValueError):
        reproduce_params(recs[1:], space, cap=cap)


def test_the_resolved_path_not_the_written_one_is_checked_against_acceptance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A path that looked innocent when written but resolves (a link swapped in after the symlink scan)
    into acceptance data is refused: the check is on the realpath, before any read."""
    import os

    paths, truth, ev, space, y = anomaly_world(tmp_path)
    write_preds(paths, "tuning/p.parquet", truth.row_ids, y * 1.0)
    hidden = write_preds(paths, "operator/labels_y.parquet", truth.row_ids, y * 1.0)
    real = os.path.realpath
    reads: list[Any] = []

    def swapped(path: Any, *a: Any, **k: Any) -> str:
        if str(path).endswith("tuning/p.parquet"):
            return str(real(paths.factory / "operator" / "labels_y.parquet"))
        return str(real(path, *a, **k))

    monkeypatch.setattr(os.path, "realpath", swapped)
    monkeypatch.setattr(devcompare, "load_scores", lambda *a, **k: reads.append(a))
    o = make_objective(paths, truth, ev, space, lambda p: DevPrediction("tuning/p.parquet", hidden.digest))
    with pytest.raises(AcceptanceAccessError) as ei:
        o(point(space))
    assert ei.value.code == "acceptance_data" and reads == []
