"""U01: anomaly baseline (robust distance), comparison (IsolationForest), threshold and Predictor.

Every project is a temporary copy built from the synthetic AI4I look-alike in
`mlops_factory.testing.fixtures` (structure checks only, never performance evidence). The
pipeline scenario runs the real pipeline workflow (Temporal); the other scenarios call the same stage
functions in-process and record to a local MLflow SQLite file (`MlflowTracking.local`).
"""

from __future__ import annotations

import itertools
import json
import shutil
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

from mlops_factory.canonical import digest_file, digest_json
from mlops_factory.cases.anomaly_demo import MODELS, STAGE_DEPS, baseline, devmetrics, iforest
from mlops_factory.cases.anomaly_demo import features as ft
from mlops_factory.cases.anomaly_demo import pipeline as ap
from mlops_factory.cases.anomaly_demo.candidate import freeze_candidate, load_frozen
from mlops_factory.cases.anomaly_demo.models import MODEL_FILES, load_scorer
from mlops_factory.cases.anomaly_demo.predictor import AnomalyPredictor
from mlops_factory.cases.anomaly_demo.threshold import select_threshold
from mlops_factory.contracts.manifests import CandidateManifest
from mlops_factory.data import validate as va
from mlops_factory.interfaces.predictor import InvalidInput, Predictor, PredictorLoadError, resolve_loader
from mlops_factory.lineage.freeze import (
    FreezeRefused,
    FrozenCandidate,
    bundle_object_digest,
    load_candidate,
    verify_candidate,
)
from mlops_factory.objects import object_dir
from mlops_factory.paths import FactoryPaths
from mlops_factory.pipelines.runner import run
from mlops_factory.testing import anomaly_demo as anomaly_project
from mlops_factory.testing.pipeline_spec import stage_deps
from mlops_factory.tracking.mlflow_adapter import TAG_BASELINE, TAG_TRIAL, MlflowTracking

ROOT = Path(__file__).resolve().parents[2]
CASE = "anomaly_demo"
N_ROWS = 600
CAP = 0.05
CAP_STATUS = "approved_by_business_owner_2026-11-15"
PKG = "src/mlops_factory/cases/anomaly_demo"
GENERIC = (
    "pyproject.toml",
    "uv.lock",
    "src/mlops_factory/pipelines/stage.py",
    "src/mlops_factory/data/validate.py",
)


# --------------------------------------------------------------------------- project helpers


_make_project = anomaly_project.make_project
_params = anomaly_project.params
_work = anomaly_project.work
_stage_inputs = anomaly_project.stage_inputs
_store = anomaly_project.local_store
_train = anomaly_project.train


def _features(root: Path, split: str) -> pd.DataFrame:
    return pd.read_parquet(_work(root) / "features" / f"{split}.parquet")


def _write_features(root: Path, split: str, frame: pd.DataFrame) -> None:
    """Replace a features file (as if upstream data changed) and keep features.json consistent."""
    work = _work(root)
    f = work / "features" / f"{split}.parquet"
    frame.reset_index(drop=True).to_parquet(f, index=False)
    meta = json.loads((work / "features.json").read_text())
    meta["files"][split] = digest_file(f)
    (work / "features.json").write_text(json.dumps(meta, indent=1, sort_keys=True))


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return [
        {c: (str(v) if c == ft.TYPE_COLUMN else float(v)) for c, v in row.items()}
        for row in frame.loc[:, list(ft.INPUT_COLUMNS)].to_dict(orient="records")
    ]


@dataclass
class Trained:
    root: Path
    paths: FactoryPaths
    store: MlflowTracking
    docs: dict[str, dict[str, Any]]
    frozen: dict[str, FrozenCandidate]
    predictors: dict[str, AnomalyPredictor]

    def dev(self) -> pd.DataFrame:
        return pd.read_parquet(_work(self.root) / "features" / "dev.parquet")

    def train_split(self) -> pd.DataFrame:
        return pd.read_parquet(self.paths.data / "splits" / CASE / "train.parquet")

    def dev_predictions(self, model_dir: str) -> pd.DataFrame:
        return pd.read_parquet(_work(self.root) / "predictions" / model_dir / "dev.parquet")


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Trained]:
    """One trained-and-frozen project shared (read-only) by the scenarios of one worker."""
    root = _make_project(tmp_path_factory.mktemp("u01-trained"))
    _stage_inputs(root)
    store = _store(root)
    docs = _train(root, store)
    frozen = {
        m: freeze_candidate(root, m, store, request_id="req-u01-test", budget_reservation_id="res-u01-test")
        for m in MODELS
    }
    paths = FactoryPaths(root)
    yield Trained(
        root, paths, store, docs, frozen, {m: load_frozen(paths, f.digest) for m, f in frozen.items()}
    )


# --------------------------------------------------------------------------- U01-S1


def test_forbidden_columns_never_reach_the_model(trained: Trained, tmp_path: Path) -> None:
    contract = ft.load_contract(ROOT)
    # the configured features are refused as soon as any forbidden/target/id column is added
    for leak in ("UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF", "Machine failure"):
        with pytest.raises(va.LeakageError):
            ft.check_contract(contract, [*ft.INPUT_COLUMNS, leak])
    # a contract that stopped declaring a failure-mode column as forbidden is refused as well
    cols = [c.model_copy(update={"role": "feature"}) if c.name == "TWF" else c for c in contract.columns]
    with pytest.raises((va.LeakageError, ft.FeatureError)):
        ft.check_contract(contract.model_copy(update={"columns": cols}), list(ft.INPUT_COLUMNS))

    # the trained models' own record of their inputs: only the six contract inputs, encoded
    allowed = set(ft.NUMERIC_COLUMNS) | {f"Type={c}" for c in ft.TYPE_CATEGORIES}
    for model_dir, doc in trained.docs.items():
        names = set(doc["fit"]["feature_names"])
        assert names <= allowed and not names & set(ft.FORBIDDEN_COLUMNS), model_dir
    iforest_model = iforest.load(_work(trained.root) / "model" / "iforest" / "model.skops")
    assert list(iforest_model.feature_names_in_) == list(ft.ENCODED_NAMES)
    base_model = baseline.RobustDistance.load(_work(trained.root) / "model" / "baseline" / "model.npz")
    assert base_model.feature_names == ft.NUMERIC_COLUMNS
    spec = json.loads((_work(trained.root) / "model" / "iforest" / "preprocess.json").read_text())
    assert set(spec["dropped"]) == set(ft.FORBIDDEN_COLUMNS)

    # behaviour: scrambling every forbidden column except the label (which selects the normals)
    # changes nothing the model learned, in a fresh project trained by the real stage code
    root = _make_project(tmp_path)
    _stage_inputs(root)
    store = _store(root)
    first = _train(root, store)
    rng = np.random.default_rng(7)

    def scramble(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["UDI"] = rng.permutation(len(out)) + 10_000
        out["Product ID"] = [f"Z{rng.integers(10**6)}" for _ in range(len(out))]
        for c in ("TWF", "HDF", "PWF", "OSF", "RNF"):
            out[c] = rng.integers(0, 2, len(out))
        return out

    for split in ("train", "dev"):
        leaked = _forbidden_view(root, split)
        _write_features(root, split, scramble(_features(root, split).assign(**leaked)))
    second = _train(root, store)
    for model_dir in MODELS:
        model_file = MODEL_FILES[MODELS[model_dir]][0]
        assert first[model_dir]["artifacts"][model_file] == second[model_dir]["artifacts"][model_file]
        assert first[model_dir]["threshold"] == second[model_dir]["threshold"]


def _forbidden_view(root: Path, split: str) -> dict[str, Any]:
    """The forbidden columns of a split, joined back onto its features file by row id (to show
    that even when they are present next to the inputs, they do not reach the model)."""
    full = pd.read_parquet(FactoryPaths(root).data / "splits" / CASE / f"{split}.parquet")
    feats = pd.read_parquet(_work(root) / "features" / f"{split}.parquet")
    joined = feats[["row_id"]].merge(full, on="row_id", how="left")
    return {c: joined[c].to_numpy() for c in ("UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF")}


def test_fit_uses_train_normals_only(trained: Trained, tmp_path: Path) -> None:
    split = trained.train_split()
    normals = split.loc[split[ft.TARGET] == 0, "row_id"].astype(str)
    for model_dir, doc in trained.docs.items():
        fit = doc["fit"]
        assert fit["rows"] == len(normals) < len(split)
        assert fit["rows_digest"] == digest_json(sorted(normals))
        assert fit["excluded_train_failures"] == int((split[ft.TARGET] == 1).sum()) > 0
        run = trained.store.get_run(doc["mlflow_run_id"])
        assert run.params["fit_rows"] == str(len(normals)), model_dir
        assert run.params["fit_rows_digest"] == digest_json(sorted(normals))

    # behaviour: rewriting the readings of train *failures* leaves both models byte-identical,
    # while changing one *normal* reading changes them (the check is not vacuous)
    root = _make_project(tmp_path)
    _stage_inputs(root)
    store = _store(root)
    ref = _train(root, store)

    def wreck_failures(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        bad = out[ft.TARGET] == 1
        for c in ft.NUMERIC_COLUMNS:
            out.loc[bad, c] = out.loc[bad, c] * 50.0 + 1e4
        out.loc[bad, ft.TYPE_COLUMN] = "H"
        return out

    _write_features(root, "train", wreck_failures(_features(root, "train")))
    same = _train(root, store)

    def nudge_one_normal(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        i = out.index[out[ft.TARGET] == 0][0]
        out.loc[i, "Torque [Nm]"] = out.loc[i, "Torque [Nm]"] + 500.0
        return out

    _write_features(root, "train", nudge_one_normal(_features(root, "train")))
    moved = _train(root, store)
    for model_dir, model_id in MODELS.items():
        f = MODEL_FILES[model_id][0]
        assert same[model_dir]["artifacts"][f] == ref[model_dir]["artifacts"][f], model_dir
        assert same[model_dir]["fit"]["rows_digest"] == ref[model_dir]["fit"]["rows_digest"]
        assert moved[model_dir]["artifacts"][f] != ref[model_dir]["artifacts"][f], model_dir

    # a train label that is neither 0 nor 1 is a data violation, never "normal"
    bad = pd.DataFrame({"row_id": ["a", "b"], ft.TARGET: [0, 2]})
    with pytest.raises(ft.FeatureError):
        ft.normal_rows(bad)
    with pytest.raises(ft.FeatureError):
        ft.normal_rows(pd.DataFrame({"row_id": ["a"], ft.TARGET: [np.nan]}))


# --------------------------------------------------------------------------- U01-S2


def test_score_direction_means_more_anomalous(trained: Trained) -> None:
    normals = trained.train_split()
    normals = normals[normals[ft.TARGET] == 0]
    center = {c: float(normals[c].median()) for c in ft.NUMERIC_COLUMNS}
    typical = {"Type": "L", **center}
    for model_dir, pred in trained.predictors.items():
        s_typical = pred.predict([typical])[0]["anomaly_score"]
        for c in ft.NUMERIC_COLUMNS:
            lo, hi = float(normals[c].min()), float(normals[c].max())
            span = hi - lo
            for far in (hi + 3 * span, lo - 3 * span):
                s_far = pred.predict([{**typical, c: far}])[0]["anomaly_score"]
                assert s_far > s_typical, (model_dir, c, far)
        if model_dir == "baseline":  # a distance: strictly increasing away from the median
            path = [center["Torque [Nm]"] + k * 5.0 for k in range(6)]
            scores = [pred.predict([{**typical, "Torque [Nm]": v}])[0]["anomaly_score"] for v in path]
            assert all(a < b for a, b in itertools.pairwise(scores)), scores

    # ranking: a labelled set of train normals plus clear outliers is ranked outliers-first
    # (average precision near 1); the reversed score would rank them last
    rng = np.random.default_rng(3)
    inl = normals.sample(60, random_state=1)
    out = inl.sample(6, random_state=2).copy()
    out["Torque [Nm]"] = rng.uniform(150, 250, len(out))
    out["Rotational speed [rpm]"] = rng.uniform(4000, 6000, len(out))
    frame = pd.concat([inl, out], ignore_index=True)
    y = np.r_[np.zeros(len(inl)), np.ones(len(out))]
    for model_dir, pred in trained.predictors.items():
        s = np.array([r["anomaly_score"] for r in pred.predict(_records(frame))])
        ap_up = devmetrics.average_precision(y, s).value
        ap_down = devmetrics.average_precision(y, -s).value
        assert ap_up is not None and ap_down is not None
        assert ap_up > 0.9 > 0.5 > ap_down, (model_dir, ap_up, ap_down)

    # the dev prediction files (evaluation input) use the same orientation as the Predictor
    dev = trained.dev()
    for model_dir, pred in trained.predictors.items():
        file_scores = trained.dev_predictions(model_dir)["score"].to_numpy()
        online = np.array([r["anomaly_score"] for r in pred.predict(_records(dev))])
        assert np.array_equal(file_scores, online), model_dir


def test_logged_status_is_part_of_the_trial_key() -> None:
    """Regression (U01 integration): approving the alert cap changed a logged param but not the trial
    key, so the next run reused the old MLflow run and was refused (TrackingConflict)."""
    meta = {"files": {"train.parquet": "sha256:" + "a" * 64}, "features": ["Type"]}
    tp = {"seed": 0, "alert_rate_cap": 0.05, "alert_rate_cap_status": "proposal_pending_business_owner"}
    approved = {**tp, "alert_rate_cap_status": "approved_by_business_owner_2026-11-15"}
    for model_dir in MODELS:
        key = ap.trial_key(model_dir, meta, tp, "sha256:" + "c" * 64)
        assert key == ap.trial_key(model_dir, meta, dict(tp), "sha256:" + "c" * 64)
        assert key != ap.trial_key(model_dir, meta, approved, "sha256:" + "c" * 64)
        assert key != ap.trial_key(model_dir, meta, {**tp, "alert_rate_cap": 0.02}, "sha256:" + "c" * 64)


# --------------------------------------------------------------------------- U01-S3


def test_threshold_respects_alert_rate_on_dev_and_is_frozen(trained: Trained) -> None:
    params = yaml.safe_load((trained.root / "pipelines" / CASE / "params.yaml").read_text())
    assert params["train"]["alert_rate_cap"] == CAP
    # the business_owner approved the 5% cap on 2026-11-15 (autonomy.yaml human_decisions)
    assert params["train"]["alert_rate_cap_status"] == CAP_STATUS
    dev = trained.dev()
    for model_dir, fc in trained.frozen.items():
        cfg = fc.manifest.inference_config
        t = cfg["threshold"]
        assert isinstance(t, float)
        assert cfg["alert_rate_cap"] == CAP and cfg["score_direction"] == "higher_is_more_anomalous"
        assert cfg["alert_rate_cap_status"] == CAP_STATUS
        # recomputed from the dev prediction file, not from what training reported
        scores = trained.dev_predictions(model_dir)["score"].to_numpy()
        alerts = int((scores >= t).sum())
        assert alerts / len(scores) <= CAP
        below = scores[scores < t]
        if below.size:  # the next lower dev score would exceed the cap: the threshold is the lowest allowed
            assert int((scores >= below.max()).sum()) > np.floor(CAP * len(scores))
        assert cfg["dev_alert_rate"] == alerts / len(scores)
        # frozen: the bundle carries the same threshold and the Predictor applies it
        man = load_candidate(trained.paths, fc.digest)
        assert man.inference_config["threshold"] == t
        bundle = object_dir(trained.paths.objects, bundle_object_digest(man))
        assert json.loads((bundle / "artifacts" / "config" / "threshold.json").read_text())["threshold"] == t
        out = trained.predictors[model_dir].predict(_records(dev))
        assert {r["threshold"] for r in out} == {t}
        assert [r["review_recommended"] for r in out] == [bool(s >= t) for s in scores]
        assert sum(r["review_recommended"] for r in out) == alerts

        # the work area moving on does not move the frozen threshold, and the old run can no
        # longer be frozen from a changed file
        work_thr = _work(trained.root) / "model" / model_dir / "threshold.json"
        original = work_thr.read_bytes()
        try:
            work_thr.write_bytes(json.dumps({**json.loads(original), "threshold": t / 2}).encode())
            assert load_frozen(trained.paths, fc.digest).threshold == t
            with pytest.raises(FreezeRefused) as info:
                freeze_candidate(
                    trained.root,
                    model_dir,
                    trained.store,
                    request_id="req-u01-test",
                    budget_reservation_id="r",
                )
            assert info.value.reason == "digest_mismatch"
        finally:
            work_thr.write_bytes(original)
        again = freeze_candidate(
            trained.root,
            model_dir,
            trained.store,
            request_id="req-u01-test",
            budget_reservation_id="res-u01-test",
        )
        assert again.digest == fc.digest and not again.created

    # selection property on tied and continuous scores: never above the cap, never needlessly high
    rng = np.random.default_rng(11)
    for _ in range(300):
        n = int(rng.integers(1, 400))
        s = (
            rng.integers(0, int(rng.integers(1, 40)), n).astype(float)
            if rng.random() < 0.5
            else rng.normal(size=n)
        )
        cap = float(rng.uniform(0.001, 0.4))
        ch = select_threshold(s, cap)
        k = int((s >= ch.threshold).sum())
        assert k == ch.alerts and k <= np.floor(cap * n)
        lower = s[s < ch.threshold]
        if lower.size:
            assert int((s >= lower.max()).sum()) > np.floor(cap * n)
    tied = np.array([5.0, 5.0, 5.0] + [1.0] * 37)
    assert select_threshold(tied, 0.05).alerts == 0  # three tied top scores cannot fit a budget of 2
    assert select_threshold(np.arange(100.0), 0.05).alerts == 5


# --------------------------------------------------------------------------- U01-S4


def test_invalid_inputs_are_rejected(trained: Trained) -> None:
    good = dict(ft.EXAMPLE_RECORD)
    cases: list[tuple[dict[str, Any], str, str]] = [
        ({**good, "Type": "X"}, "Type", "unknown category"),
        ({**good, "Type": "l"}, "Type", "unknown category"),
        ({**good, "Type": 1}, "Type", "must be a string"),
        ({k: v for k, v in good.items() if k != "Torque [Nm]"}, "Torque [Nm]", "missing field"),
        ({k: v for k, v in good.items() if k != "Type"}, "Type", "missing field"),
        ({**good, "Torque [Nm]": None}, "Torque [Nm]", "missing value"),
        ({**good, "Torque [Nm]": float("nan")}, "Torque [Nm]", "finite number"),
        ({**good, "Tool wear [min]": float("inf")}, "Tool wear [min]", "finite number"),
        ({**good, "Air temperature [K]": "300"}, "Air temperature [K]", "finite number"),
        ({**good, "Rotational speed [rpm]": True}, "Rotational speed [rpm]", "finite number"),
        ({**good, "Rotational speed [rpm]": 10**400}, "Rotational speed [rpm]", "finite number"),
        ({**good, "Machine failure": 0}, "Machine failure", "unexpected field"),
        ({**good, "TWF": 1}, "TWF", "unexpected field"),
        ({**good, "UDI": 17}, "UDI", "unexpected field"),
    ]
    for pred in trained.predictors.values():
        assert isinstance(pred, Predictor)
        for rec, field, error in cases:
            before = dict(rec)
            with pytest.raises(InvalidInput) as info:
                pred.predict([good, rec])
            errs = info.value.errors
            assert any(e["index"] == 1 and e["field"] == field and error in e["error"] for e in errs), errs
            assert all(e["index"] == 1 for e in errs), errs  # the valid record is not blamed
            assert rec.keys() == before.keys()  # input not mutated
        with pytest.raises(InvalidInput):
            pred.predict([good] * (pred.info.max_batch + 1))
        with pytest.raises(InvalidInput):
            pred.validate(good)  # type: ignore[arg-type]  # one record, not a list
        with pytest.raises(InvalidInput):
            pred.validate(["not a record"])  # type: ignore[list-item]
        assert pred.predict([]) == []
        # numbers given as ints are accepted and normalized; the record itself is unchanged
        as_int = {**good, "Rotational speed [rpm]": 1500, "Tool wear [min]": np.int64(100)}
        assert pred.validate([as_int])[0]["Rotational speed [rpm]"] == 1500.0
        assert pred.predict([as_int]) == pred.predict([good])
    # unknown Type in a data frame (training/dev path) is rejected, not encoded as all-zero
    with pytest.raises(ft.FeatureError):
        ft.encode(pd.DataFrame([{**good, "Type": "X"}]))
    with pytest.raises(ft.FeatureError):
        ft.encode(pd.DataFrame([{**good, "Torque [Nm]": np.nan}]))


def test_extreme_values_are_scored_not_crashed(trained: Trained) -> None:
    good = dict(ft.EXAMPLE_RECORD)
    extremes = [
        {**good, "Torque [Nm]": 1e308},
        {**good, "Torque [Nm]": -1e308},
        {**good, "Rotational speed [rpm]": 0.0},
        {**good, "Tool wear [min]": 1e12, "Air temperature [K]": -1e300},
        {
            "Type": "H",
            "Air temperature [K]": 1.7e308,
            "Process temperature [K]": -1.7e308,
            "Rotational speed [rpm]": 1e300,
            "Torque [Nm]": 5e-324,
            "Tool wear [min]": 9e307,
        },
    ]
    for model_dir, pred in trained.predictors.items():
        ref = pred.predict([good])[0]["anomaly_score"]
        out = pred.predict(extremes)
        assert len(out) == len(extremes)
        for rec, r in zip(extremes, out, strict=True):
            assert set(r) == {"anomaly_score", "threshold", "review_recommended"}
            assert isinstance(r["anomaly_score"], float) and np.isfinite(r["anomaly_score"])
            assert isinstance(r["review_recommended"], bool)
            assert r["anomaly_score"] > ref, (model_dir, rec)
            assert r["review_recommended"] is (r["anomaly_score"] >= r["threshold"])
        assert pred.predict(extremes) == out  # deterministic
        # saturation, not overflow: beyond the train range a larger reading scores the same
        # (baseline: robust z capped; IsolationForest: every split lies inside the train range)
        far = [pred.predict([{**good, "Torque [Nm]": v}])[0]["anomaly_score"] for v in (1e6, 1e30, 1e308)]
        if model_dir == "iforest":
            assert far[0] == far[1] == far[2] == out[0]["anomaly_score"], far
        else:
            assert far[0] < far[1] == far[2] == out[0]["anomaly_score"], far
        # every reading pushed far out at once is recommended for review by both models
        assert out[4]["review_recommended"], (model_dir, out[4])
    # the baseline distance recommends each single far-out reading as well
    assert all(r["review_recommended"] for r in trained.predictors["baseline"].predict(extremes))


# --------------------------------------------------------------------------- U01-S5


def test_single_class_evaluation_is_inconclusive(tmp_path: Path) -> None:
    for y in (np.zeros(20), np.ones(20), np.zeros(0)):
        s = np.linspace(0, 1, y.size)
        for m in devmetrics.dev_metrics(y, s, 0.5).values():
            assert m.status == "inconclusive" and m.value is None and m.reason, m
    # mixed classes: hand-computable values (ranks 1 and 3 are failures)
    y, s = np.array([1, 0, 1, 0]), np.array([0.4, 0.3, 0.2, 0.1])
    got = devmetrics.dev_metrics(y, s, 0.25)
    assert got["average_precision"].value == pytest.approx((1 + 2 / 3) / 2)
    assert got["recall_at_alert_rate"].value == 0.5
    assert got["average_precision"].status == "ok" and got["average_precision"].n_positive == 2

    # through the train stage: a dev set with only normals / only failures records no metric value
    root = _make_project(tmp_path)
    _stage_inputs(root)
    store = _store(root)
    original = pd.read_parquet(_work(root) / "features" / "dev.parquet")
    for keep in (0, 1):
        dev_only = original[original[ft.TARGET] == keep]
        assert len(dev_only) > 0
        _write_features(root, "dev", dev_only)
        docs = _train(root, store)
        for model_dir, doc in docs.items():
            for name in ("average_precision", "recall_at_alert_rate"):
                m = doc["dev_metrics"][name]
                assert m["status"] == "inconclusive" and m["value"] is None, (keep, model_dir, m)
            run = store.get_run(doc["mlflow_run_id"])
            assert (
                "dev.average_precision" not in run.metrics and "dev.recall_at_alert_rate" not in run.metrics
            )
            assert run.tags["dev.average_precision.status"] == "inconclusive"
            assert run.metrics["dev.alert_rate"] <= CAP  # the alert rate needs no labels


# --------------------------------------------------------------------------- U01-S6


@pytest.mark.slow
@pytest.mark.timeout(900)
def test_pipeline_trains_baseline_and_comparison_with_mlflow_evidence(tmp_path: Path) -> None:
    root = _make_project(tmp_path)
    spec_deps = stage_deps(root, CASE)
    package = {str(p.relative_to(ROOT)) for p in (ROOT / PKG).glob("*.py")}
    for name in ("train", "predict_dev"):
        deps = set(spec_deps[name]["deps"])
        assert set(STAGE_DEPS[name]) <= deps
    # every adapter module the stages can import is a train dependency (only the freeze/serving
    # modules are not part of the DAG)
    # freeze, serving and trusted-side evaluation inputs are not training inputs
    not_train = {f"{PKG}/candidate.py", f"{PKG}/predictor.py", f"{PKG}/evaldata.py"}
    assert package - set(spec_deps["train"]["deps"]) == not_train

    rec = run(root, CASE)
    assert rec["exit_code"] == 0, rec["stderr_tail"]
    assert rec["ran"] == ["validate", "split", "features", "train", "predict_dev"]

    paths = FactoryPaths(root)
    work = paths.work / CASE
    store = _store(root)
    split = pd.read_parquet(paths.data / "splits" / CASE / "train.parquet")
    dev = pd.read_parquet(paths.data / "splits" / CASE / "dev.parquet")
    n_normal = int((split[ft.TARGET] == 0).sum())
    runs = {}
    for model_dir, model_id in MODELS.items():
        doc = json.loads((work / "model" / model_dir / "train.json").read_text())
        found = store.find_runs(TAG_TRIAL, doc["trial_key"])
        assert [r.run_id for r in found] == [doc["mlflow_run_id"]]
        r = found[0]
        runs[model_dir] = r
        assert r.status == "FINISHED" and r.experiment == "anomaly_demo"
        assert r.tags[TAG_BASELINE] == ("true" if model_dir == "baseline" else "false")
        assert r.params["model_id"] == model_id and r.params["fit_rows"] == str(n_normal)
        assert r.params["alert_rate_cap"] == repr(CAP)
        assert 0.0 <= r.metrics["dev.average_precision"] <= 1.0
        assert 0.0 <= r.metrics["dev.recall_at_alert_rate"] <= 1.0
        assert (
            r.metrics["dev.alert_rate"] <= CAP and r.metrics["dev.threshold"] == doc["threshold"]["threshold"]
        )
        assert r.metrics["resource.wall_seconds"] >= 0
        for split_name in ("train", "dev"):
            assert r.tags[f"factory.dataset.anomaly-features.{split_name}"] == digest_file(
                work / "features" / f"{split_name}.parquet"
            )
        # the run's artifacts are the work files (same digests as recorded in params)
        art = Path(store.client.get_run(r.run_id).info.artifact_uri.removeprefix("file://")) / "model"
        for name, digest in doc["artifacts"].items():
            assert r.params[f"artifact.{name}"] == digest == digest_file(art / name)
            assert digest_file(work / "model" / model_dir / name) == digest
        assert (art / "signature.json").is_file()
        # dev predictions: row ids of dev, a float score, and no label column
        pred = pd.read_parquet(work / "predictions" / model_dir / "dev.parquet")
        assert list(pred.columns) == ["row_id", "score"]
        assert pred["row_id"].tolist() == dev["row_id"].astype(str).tolist()
        assert pred["score"].dtype == np.float64 and np.isfinite(pred["score"]).all()
    assert runs["baseline"].run_id != runs["iforest"].run_id

    # a cache hit is not a new training run: nothing re-runs and MLflow has the same two runs
    again = run(root, CASE)
    assert again["exit_code"] == 0 and again["ran"] == [], again
    for model_dir, r in runs.items():
        doc = json.loads((work / "model" / model_dir / "train.json").read_text())
        assert [x.run_id for x in store.find_runs(TAG_TRIAL, doc["trial_key"])] == [r.run_id]


# --------------------------------------------------------------------------- U01-S7


def test_frozen_candidate_loads_as_predictor(trained: Trained, tmp_path: Path) -> None:
    dev = trained.dev()
    records = _records(dev)
    for model_dir, fc in trained.frozen.items():
        model_id = MODELS[model_dir]
        check = verify_candidate(trained.paths, fc.digest, data=True)
        assert check.ok, check.problems
        man = fc.manifest
        mv = trained.store.get_model_version(
            f"anomaly_demo-{model_id}", int(man.run.mlflow_model_version or 0)
        )
        assert mv.run_id == man.run.mlflow_run_id == trained.docs[model_dir]["mlflow_run_id"]
        art = {a.path: a for a in man.artifacts}
        if model_id == "iforest":
            assert art["model/model.skops"].trusted_types == ["sklearn.tree._tree.Tree"]
        else:
            assert art["model/model.npz"].loader == "npz"

        bundle = object_dir(trained.paths.objects, bundle_object_digest(man))
        pred = resolve_loader(CASE)(bundle, man)  # the loader serving and batch use
        assert isinstance(pred, Predictor)
        info = pred.info
        assert info.case == CASE and info.candidate == fc.digest == man.content_digest()
        assert info.model_id == model_id and info.model_version == mv.version
        assert info.input_schema == man.input_schema and info.output_schema == man.output_schema
        pred.warmup()

        # local inference = the saved work model scored directly = the dev prediction file
        out = pred.predict(records)
        work_model = _work(trained.root) / "model" / model_dir / MODEL_FILES[model_id][0]
        local = load_scorer(model_id, work_model).score(ft.encode(ft.select(dev)))
        online = np.array([r["anomaly_score"] for r in out])
        assert np.array_equal(online, local)
        assert np.array_equal(online, trained.dev_predictions(model_dir)["score"].to_numpy())
        assert pred.predict(records) == out
        # plain JSON values (the server encodes with allow_nan=False)
        assert all(type(r["anomaly_score"]) is float and type(r["review_recommended"]) is bool for r in out)
        assert all(type(r["threshold"]) is float for r in out)
        json.dumps(out, allow_nan=False)

        # the serving entry point (S01) accepts the candidate: its identity checks match the manifest
        from mlops_factory.serving.loader import load_predictor

        served = load_predictor(trained.paths, fc.digest)
        assert served.warmed and served.manifest == man
        assert served.predictor.info == info
        assert served.predictor.predict(records) == out

        # a damaged copy of the bundle or a candidate of another case does not load
        broken = tmp_path / f"bundle-{model_dir}"
        shutil.copytree(bundle, broken)
        target = broken / "artifacts" / "model" / MODEL_FILES[model_id][0]
        target.chmod(0o644)
        data = bytearray(target.read_bytes())
        data[len(data) // 2] ^= 0x01
        target.write_bytes(bytes(data))
        with pytest.raises(PredictorLoadError):
            resolve_loader(CASE)(broken, man)
        other = CandidateManifest.model_validate({**man.model_dump(), "case": "fraud_demo"})
        with pytest.raises(PredictorLoadError):
            resolve_loader(CASE)(bundle, other)
