"""U03: forecast case (seasonal naive 168h, HistGradientBoosting on lags/calendar, rolling-origin report).

Every project is a temporary copy built from the synthetic Bike Sharing look-alike in
`mlops_factory.testing.fixtures` (re-dated by `mlops_factory.testing.forecast_demo`; structure checks only,
never performance evidence). One trained-and-frozen template is shared read-only by the scenarios
(built once per run under a file lock); scenarios that write work on a copy. The pipeline scenario
runs the real pipeline workflow (Temporal); the others call the same stage functions in-process and
record to a local MLflow SQLite file.
"""

from __future__ import annotations

import copy
import fcntl
import itertools
import json
import os
import shutil
import socket
import sqlite3
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
import yaml

from mlops_factory.canonical import digest_file, digest_json
from mlops_factory.cases.forecast_demo import MODELS, PARAMS, STAGE_DEPS, builder, naive
from mlops_factory.cases.forecast_demo import features as ft
from mlops_factory.cases.forecast_demo import pipeline as fp
from mlops_factory.cases.forecast_demo.candidate import freeze_candidate, load_frozen
from mlops_factory.cases.forecast_demo.evaldata import dev_inputs
from mlops_factory.cases.forecast_demo.models import load_dir
from mlops_factory.cases.forecast_demo.predictor import ForecastPredictor
from mlops_factory.cases.forecast_demo.report import rolling_origin_report, slice_mask
from mlops_factory.contracts.contracts import EvaluationContract
from mlops_factory.contracts.manifests import CandidateManifest
from mlops_factory.contracts.registry import load_document
from mlops_factory.data import validate as va
from mlops_factory.interfaces.cases import (
    FORECAST_CALENDAR,
    canonical_time,
    input_schema,
    output_fields,
    output_schema,
    parse_time,
)
from mlops_factory.interfaces.predictor import InvalidInput, Predictor, PredictorLoadError, resolve_loader
from mlops_factory.lineage.freeze import bundle_object_digest, load_candidate, verify_candidate
from mlops_factory.objects import object_dir
from mlops_factory.paths import FactoryPaths
from mlops_factory.pipelines import stage
from mlops_factory.pipelines.runner import run
from mlops_factory.testing import forecast_demo as tf
from mlops_factory.testing.pipeline_spec import stage_deps
from mlops_factory.tracking.mlflow_adapter import TAG_BASELINE, TAG_TRIAL, MlflowTracking

ROOT = Path(__file__).resolve().parents[2]
CASE = "forecast_demo"
PKG = "src/mlops_factory/cases/forecast_demo"
HOUR = pd.Timedelta(hours=1)
TREE = "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"


def T(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz="UTC")


# --------------------------------------------------------------------------- template


@dataclass(frozen=True)
class Trained:
    root: Path
    paths: FactoryPaths
    frozen: dict[str, str]  # model dir -> candidate digest
    predictors: dict[str, ForecastPredictor]

    @property
    def work(self) -> Path:
        return self.paths.work / CASE

    def split(self, name: str) -> pd.DataFrame:
        return pd.read_parquet(self.paths.data / "splits" / CASE / f"{name}.parquet")

    def features(self, name: str) -> pd.DataFrame:
        return pd.read_parquet(self.work / "features" / f"{name}.parquet")

    def doc(self, model_dir: str) -> dict[str, Any]:
        doc: dict[str, Any] = json.loads((self.work / "model" / model_dir / "train.json").read_text())
        return doc

    def report(self, model_dir: str) -> dict[str, Any]:
        rep: dict[str, Any] = json.loads((self.work / "model" / model_dir / "dev_report.json").read_text())
        return rep

    def dev_predictions(self, model_dir: str) -> pd.DataFrame:
        return pd.read_parquet(self.work / "predictions" / model_dir / "dev.parquet")

    def manifest(self, model_dir: str) -> CandidateManifest:
        return load_candidate(self.paths, self.frozen[model_dir])


def _build_template(base: Path) -> tuple[Path, dict[str, str]]:
    root = tf.make_project(base)
    tf.stage_inputs(root)
    store = tf.local_store(root)
    tf.train(root, store)
    frozen = {
        m: freeze_candidate(root, m, store, request_id="req-u03-test", budget_reservation_id="res-u03-test")
        for m in MODELS
    }
    return root, {m: fc.digest for m, fc in frozen.items()}


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory) -> Trained:
    """One trained project per run: under xdist the workers share it (built once, under a lock)."""
    run_id = os.environ.get("PYTEST_XDIST_TESTRUNUID")
    if not run_id:
        root, frozen = _build_template(tmp_path_factory.mktemp("u03"))
    else:
        shared = tmp_path_factory.getbasetemp().parent / f"u03-template-{run_id}"
        shared.mkdir(exist_ok=True)
        with (shared / "lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            marker = shared / "template.json"
            if marker.is_file():
                doc = json.loads(marker.read_text())
                root, frozen = Path(doc["root"]), dict(doc["frozen"])
            else:
                root, frozen = _build_template(shared / "build")
                marker.write_text(json.dumps({"root": str(root), "frozen": frozen}))
    paths = FactoryPaths(root)
    return Trained(root, paths, frozen, {m: load_frozen(paths, d) for m, d in frozen.items()})


def _copy(trained: Trained, tmp_path: Path) -> Path:
    root = tmp_path / "proj"
    shutil.copytree(trained.root, root, symlinks=True)
    return root


def _fresh_store(tmp_path: Path) -> MlflowTracking:
    """A tracking store of its own (the copied store's experiment points at the template's artifacts)."""
    return MlflowTracking.local(tmp_path / "mlflow-fresh")


def _write_features(root: Path, split: str, frame: pd.DataFrame) -> None:
    """Replace a features file (as if upstream data changed) and keep features.json consistent."""
    work = tf.work(root)
    f = work / "features" / f"{split}.parquet"
    frame.reset_index(drop=True).to_parquet(f, index=False)
    meta = json.loads((work / "features.json").read_text())
    meta["files"][split] = digest_file(f)
    (work / "features.json").write_text(json.dumps(meta, indent=1, sort_keys=True))


def _series(trained: Trained) -> pd.DataFrame:
    """train + dev split rows (the full hourly grid of the fixture)."""
    return pd.concat([trained.split("train"), trained.split("dev")], ignore_index=True)


def _cnt_at(series: pd.DataFrame) -> dict[pd.Timestamp, float]:
    """Observed counts by hour (independent of the adapter's grid code)."""
    obs = series[~series["target_missing"]]
    return {pd.Timestamp(t): float(c) for t, c in zip(obs["ts"], obs["cnt"], strict=True)}


def _evaluation_contract() -> EvaluationContract:
    doc = load_document(ROOT / "contracts" / "cases" / CASE / "evaluation.yaml", expect=EvaluationContract)
    assert isinstance(doc, EvaluationContract)
    return doc


def _expected_naive(
    t: pd.Timestamp, cnt: dict[pd.Timestamp, float], profile: dict[tuple[int, int], float]
) -> tuple[float, str]:
    """The fixed rule seasonal-naive/1, computed independently from the split."""
    for lag, source in ((168, "lag_168h"), (336, "lag_336h")):
        if t - lag * HOUR in cnt:
            return cnt[t - lag * HOUR], source
    return profile[((t.dayofweek + 1) % 7, t.hour)], "profile"


def _train_profile(trained: Trained) -> dict[tuple[int, int], float]:
    tr = trained.split("train")
    tr = tr[~tr["target_missing"]]
    means = tr.groupby([tr["weekday"].astype(int), tr["hr"].astype(int)])["cnt"].mean()
    return {(int(w), int(h)): float(v) for (w, h), v in means.items()}


def _request(trained: Trained, origin: pd.Timestamp) -> dict[str, Any]:
    grid = builder.series([trained.split("train"), trained.split("dev")])
    return builder.build_request(grid, origin)


# --------------------------------------------------------------------------- U03-S1


def test_time_axis_is_checked_before_training(trained: Trained, tmp_path: Path) -> None:
    # the facts of the check are part of the training record
    series = {s: trained.split(s) for s in ("train", "dev")}
    for model_dir in MODELS:
        axis = trained.doc(model_dir)["time_axis"]
        assert axis["spacing"] == "1h" and axis["boundary_gap_hours"] == 0
        for s, frame in series.items():
            assert axis[s]["grid_hours"] == len(frame)
            assert axis[s]["missing_target_hours"] == int(frame["target_missing"].sum()) > 0
            assert axis[s]["first"] == frame["ts"].min().isoformat()
    assert series["dev"]["ts"].min() - series["train"]["ts"].max() == HOUR

    root = _copy(trained, tmp_path)
    work = tf.work(root)
    shutil.rmtree(work / "model")
    shutil.rmtree(work / "predictions")
    store = _fresh_store(tmp_path)
    original = {s: pd.read_parquet(work / "features" / f"{s}.parquet") for s in ("train", "dev")}
    meta_text = (work / "features.json").read_text()

    def gap(df: pd.DataFrame) -> pd.DataFrame:
        return df.drop(index=500)

    def duplicate(df: pd.DataFrame) -> pd.DataFrame:
        return pd.concat([df.iloc[:401], df.iloc[400:]], ignore_index=True)

    def swapped(df: pd.DataFrame) -> pd.DataFrame:
        idx = list(range(len(df)))
        idx[300], idx[301] = idx[301], idx[300]
        return df.iloc[idx]

    def off_hour(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out.loc[200, "ts"] = out.loc[200, "ts"] + pd.Timedelta(minutes=30)
        return out

    def naive_time(df: pd.DataFrame) -> pd.DataFrame:
        return df.assign(ts=df["ts"].dt.tz_localize(None))

    def flag_disagrees(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        i = out.index[~out["target_missing"]][10]
        out.loc[i, "target_missing"] = True
        return out

    def hour_mismatch(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        i = out.index[~out["target_missing"]][20]
        out.loc[i, "hr"] = (out.loc[i, "hr"] + 1) % 24
        return out

    def dev_overlaps_train(df: pd.DataFrame) -> pd.DataFrame:
        return df.assign(ts=df["ts"] - pd.Timedelta(days=7))

    def working_contradiction(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        weekday = (~out["target_missing"]) & out["weekday"].between(1, 5) & (out["holiday"] == 0)
        out.loc[out.index[weekday][3], "workingday"] = 0.0
        return out

    def fractional_weathersit(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out.loc[out.index[~out["target_missing"]][30], ft.LAG_PREFIX + "weathersit"] = 1.5
        return out

    corruptions: list[tuple[str, Callable[[pd.DataFrame], pd.DataFrame], str]] = [
        ("train", gap, "not equally spaced by 1h"),
        ("dev", gap, "not equally spaced by 1h"),
        ("train", working_contradiction, "workingday disagrees with weekday/holiday"),
        ("dev", fractional_weathersit, "'weathersit' must be a whole number"),
        ("train", duplicate, "duplicate hours"),
        ("train", swapped, "not strictly increasing"),
        ("train", off_hour, "not on the hour"),
        ("dev", naive_time, "aware UTC"),
        ("train", flag_disagrees, "disagrees with missing"),
        ("dev", hour_mismatch, "calendar 'hr' disagrees"),
        ("dev", dev_overlaps_train, "does not start after the end of train"),
    ]
    for split, corrupt, expected in corruptions:
        _write_features(root, split, corrupt(original[split]))
        with pytest.raises(ft.TimeAxisError) as info:
            fp.train(root, work, tf.params(root), tracking=store)
        assert expected in str(info.value), (corrupt.__name__, str(info.value))
        _write_features(root, split, original[split])
        # refused before anything was fitted or recorded
        assert not (work / "model").exists(), corrupt.__name__
        assert store.client.get_experiment_by_name("forecast_demo") is None
    assert (work / "features.json").read_text() == meta_text

    # availability: the weather must have arrived as lagged inputs with the contract's lag, and a
    # contract lag longer than the 1h these features use is refused
    meta = json.loads(meta_text)
    (work / "features.json").write_text(json.dumps({**meta, "lagged_inputs": {}}))
    with pytest.raises(va.LeakageError):
        fp.train(root, work, tf.params(root), tracking=store)
    (work / "features.json").write_text(meta_text)
    data = yaml.safe_load((root / "contracts/cases/forecast_demo/data.yaml").read_text())
    for col in data["columns"]:
        if col["name"] == "temp":
            col["available_after"] = "2h"
    (root / "contracts/cases/forecast_demo/data.yaml").write_text(
        yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
    )
    with pytest.raises(va.LeakageError, match="available only after 2h"):
        fp.train(root, work, tf.params(root), tracking=store)
    assert not (work / "model").exists()
    assert store.client.get_experiment_by_name("forecast_demo") is None


def test_features_are_invariant_to_values_after_the_origin(trained: Trained) -> None:
    combined = pd.concat([trained.features("train"), trained.features("dev")], ignore_index=True)
    calendar = combined.set_index("ts")[list(ft.CALENDAR)]
    dev_origins = ft.origins(trained.features("dev"))["ts"]
    train_origins = ft.origins(trained.features("train"))["ts"]
    probes = [
        T("2012-05-01 00:00"),  # first dev origin; its 1h lag is a missing train hour
        T("2012-05-07 05:00"),  # both seasonal lags missing
        T("2012-05-14 02:00"),  # right after the Sunday-Monday gap
        T("2012-05-14 03:00"),
        T("2012-05-21 00:00"),  # Monday 00:00 one week after the gap
        train_origins.iloc[500],  # a train origin
        *dev_origins.iloc[::97].tolist(),
    ]
    assert set(probes) <= {*dev_origins, *train_origins}

    def build(data: pd.DataFrame, t: pd.Timestamp) -> pd.DataFrame:
        frame = data
        if not (data["ts"] == t).any():  # the target hour's calendar is known in advance; nothing else
            row = {
                **dict.fromkeys(data.columns, np.nan),
                "ts": t,
                "row_id": "probe",
                **calendar.loc[t].to_dict(),
            }
            frame = pd.concat([data, pd.DataFrame([row]).astype({"ts": data["ts"].dtype})], ignore_index=True)
        grid = ft.Grid.from_frames([frame])
        pos = grid.positions([t])
        w, wx = grid.windows(pos)
        return pd.DataFrame(ft.window_features(w, wx, grid.calendar[pos]), columns=list(ft.FEATURE_NAMES))

    # the shared point-in-time gate (data/validate.py): features from all rows == features from the
    # rows already available at the origin (row time + 1h <= origin)
    va.check_point_in_time(build, combined, "ts", probes, available_after=HOUR)

    # the gate is not vacuous: a feature that reads the target hour's own count is caught
    def leaky(data: pd.DataFrame, t: pd.Timestamp) -> pd.DataFrame:
        out = build(data, t)
        hit = data.loc[data["ts"] == t, "cnt"]
        return out.assign(leak=float(hit.iloc[0]) if len(hit) else np.nan)

    with pytest.raises(va.LeakageError):
        va.check_point_in_time(leaky, combined, "ts", probes[:3], available_after=HOUR)

    # shift: window column k is exactly the count of origin - (336 - k) h; the weather input is the
    # hour before the origin; looked up independently by time
    cnt = _cnt_at(_series(trained))
    wx_at = combined.set_index("ts")[[ft.LAG_PREFIX + w for w in ft.WEATHER]]
    grid = ft.Grid.from_frames([trained.features("train"), trained.features("dev")])
    w, wx = grid.windows(grid.positions(probes))
    for i, t in enumerate(probes):
        expect = [cnt.get(t - lag * HOUR, np.nan) for lag in range(ft.HISTORY_HOURS, 0, -1)]
        np.testing.assert_array_equal(w[i], np.array(expect))
        prev = t - HOUR
        want = (
            wx_at.loc[prev].to_numpy(dtype=float)
            if prev in wx_at.index and prev in cnt
            else np.full(5, np.nan)
        )
        np.testing.assert_array_equal(wx[i], want)

    # perturbing every value at and after the origin (counts, weather, the target components) changes
    # neither the features, the requests, nor the predictions of either model at that origin
    rng = np.random.default_rng(5)
    split_series = _series(trained)
    models = {m: load_dir(MODELS[m], trained.work / "model" / m) for m in MODELS}
    for t in probes[:6]:
        future = combined["ts"] >= t
        moved = combined.copy()
        moved.loc[future, "cnt"] = rng.integers(0, 900, int(future.sum())).astype(float)
        for c in ft.WEATHER:
            moved.loc[future, ft.LAG_PREFIX + c] = rng.uniform(0, 1, int(future.sum()))
        assert build(moved, t).equals(build(combined, t))
        g0 = ft.Grid.from_frames([combined])
        g1 = ft.Grid.from_frames([moved])
        for m, forecaster in models.items():
            p0 = forecaster.predict(*g0.windows(g0.positions([t])), g0.calendar[g0.positions([t])])
            p1 = forecaster.predict(*g1.windows(g1.positions([t])), g1.calendar[g1.positions([t])])
            assert all(np.array_equal(a, b) for a, b in zip(p0, p1, strict=True)), (m, t)
        raw = split_series.copy()
        fut = raw["ts"] >= t
        for c in ("cnt", "casual", "registered", *ft.WEATHER):
            raw.loc[fut, c] = rng.uniform(0, 500, int(fut.sum()))
        assert builder.build_request(builder.series([raw]), t) == builder.build_request(
            builder.series([split_series]), t
        )
        # non-vacuous: the hour just before the origin does move the features
        before = combined.copy()
        before.loc[before["ts"] == t - HOUR, "cnt"] = 12345.0
        before.loc[before["ts"] == t - HOUR, ft.LAG_PREFIX + "temp"] = 0.987
        changed = build(before, t)
        assert changed["cnt_lag_1h"].iloc[0] == 12345.0 and changed["temp_lag_1h"].iloc[0] == 0.987


# --------------------------------------------------------------------------- U03-S2


def test_future_weather_and_target_components_are_refused(trained: Trained, tmp_path: Path) -> None:
    contract = ft.load_contract(ROOT)
    features, lagged = list(PARAMS["features"]), list(PARAMS["lagged_inputs"])
    ft.check_contract(contract, features, lagged)  # the shipped configuration passes
    # same-interval weather, the target and its components (and the id) as features are refused
    for leak in (*ft.WEATHER, "cnt", "casual", "registered", "instant"):
        with pytest.raises(va.LeakageError):
            ft.check_contract(contract, [*features, leak], lagged)
    for leak in ("casual", "registered", "cnt"):  # also when passed as "lagged" inputs
        with pytest.raises(va.LeakageError):
            ft.check_contract(contract, features, [*lagged, leak])
    # a contract that stopped forbidding a component, or that delays the weather beyond 1h, is refused
    cols = [c.model_copy(update={"role": "feature"}) if c.name == "casual" else c for c in contract.columns]
    with pytest.raises(va.LeakageError):
        ft.check_contract(contract.model_copy(update={"columns": cols}), features, lagged)
    cols = [
        c.model_copy(update={"available_after": "3h"}) if c.name == "hum" else c for c in contract.columns
    ]
    with pytest.raises(va.LeakageError):
        ft.check_contract(contract.model_copy(update={"columns": cols}), features, lagged)

    # the generic features stage refuses them too, and renames the weather to lagged inputs
    root = _copy(trained, tmp_path)
    work = tf.work(root)
    p = tf.params(root)
    with pytest.raises(va.LeakageError):
        stage.stage_features(root, CASE, work, {**p, "features": [*p["features"], "temp"]})
    with pytest.raises(SystemExit):
        stage.stage_features(root, CASE, work, {**p, "lagged_inputs": [*p["lagged_inputs"], "casual"]})
    cols_in_file = set(trained.features("dev").columns)
    assert {ft.LAG_PREFIX + w for w in ft.WEATHER} <= cols_in_file
    assert not cols_in_file & {*ft.WEATHER, "casual", "registered", "instant"}

    # the model's inputs: calendar, past counts and the weather of the hour before the origin only
    model = load_dir("hgb-lag", trained.work / "model" / "hgb")
    names = [str(n) for n in model.model.feature_names_in_]  # type: ignore[attr-defined]
    assert names == list(ft.FEATURE_NAMES)
    assert not set(names) & {*ft.WEATHER, "cnt", "casual", "registered"}
    assert all(n.startswith("cal_") or "_lag_" in n or n.startswith("cnt_") for n in names)

    # the weather of the target interval [t, t+1h) does not reach the features of origin t; the
    # weather of [t-1h, t) does
    combined = pd.concat([trained.features("train"), trained.features("dev")], ignore_index=True)
    grid = ft.Grid.from_frames([combined])
    t = T("2012-05-22 08:00")
    pos = grid.positions([t])
    base = ft.window_features(*grid.windows(pos), grid.calendar[pos])
    for when, should_change in ((t, False), (t + HOUR, False), (t - HOUR, True)):
        moved = combined.copy()
        for w in ft.WEATHER:
            moved.loc[moved["ts"] == when, ft.LAG_PREFIX + w] = 3.0
        g = ft.Grid.from_frames([moved])
        x = ft.window_features(*g.windows(pos), g.calendar[pos])
        assert (not np.array_equal(x, base)) is should_change, when

    # the known future calendar is used: the features carry the *target* hour's calendar
    dev = ft.origins(trained.features("dev"))
    dpos = grid.positions(dev["ts"])
    x = ft.window_features(*grid.windows(dpos), grid.calendar[dpos])
    for c in FORECAST_CALENDAR:
        np.testing.assert_array_equal(x[:, ft.FEATURE_NAMES.index(f"cal_{c}")], dev[c].to_numpy(dtype=float))
    holiday = dev["holiday"].to_numpy() == 1
    assert holiday.any() and (x[holiday, ft.FEATURE_NAMES.index("cal_workingday")] == 0).all()

    # adding casual/registered next to the inputs and scrambling them changes nothing the models learn
    rng = np.random.default_rng(9)
    for split in ("train", "dev"):
        feats = pd.read_parquet(work / "features" / f"{split}.parquet")
        full = trained.split(split).set_index("row_id")
        leaked = feats.assign(
            casual=full.loc[feats["row_id"], "casual"].to_numpy(),
            registered=rng.permutation(full.loc[feats["row_id"], "registered"].to_numpy()),
        )
        _write_features(root, split, leaked)
    again = fp.train(root, work, tf.params(root), tracking=_fresh_store(tmp_path))
    for model_dir in MODELS:
        ref = trained.doc(model_dir)
        assert again[model_dir]["artifacts"] == ref["artifacts"], model_dir
        assert again[model_dir]["dev_predictions_digest"] == ref["dev_predictions_digest"]

    # requests cannot carry them either: unknown fields are refused, and so is the target interval
    good = _request(trained, t)
    pred = trained.predictors["hgb"]
    for bad, field in (
        ({**good, "casual": 3}, "casual"),
        ({**good, "temp": 0.4}, "temp"),
        ({**good, "cnt": 100.0}, "cnt"),
    ):
        with pytest.raises(InvalidInput) as info:
            pred.predict([bad])
        assert any(e["field"] == field and e["error"] == "unexpected field" for e in info.value.errors)
    leak_entry = {**good["history"][-1], "ts": canonical_time(t), "temp": 0.9}  # weather of [t, t+1h)
    with pytest.raises(InvalidInput) as info:
        pred.predict([{**good, "history": [*good["history"][1:], leak_entry]}])
    assert any(e["field"] == "history" and "at or after the origin" in e["error"] for e in info.value.errors)
    extra = [dict(e, registered=1) if k == 5 else e for k, e in enumerate(good["history"])]
    with pytest.raises(InvalidInput) as info:
        pred.predict([{**good, "history": extra}])
    assert any(e["field"] == "history" and "unexpected field" in e["error"] for e in info.value.errors)


# --------------------------------------------------------------------------- U03-S3


def test_missing_lags_use_the_fixed_fallback_across_week_boundaries(trained: Trained) -> None:
    series = _series(trained)
    cnt = _cnt_at(series)
    profile = _train_profile(trained)
    base = trained.dev_predictions("baseline").set_index("row_id")
    comp = trained.dev_predictions("hgb").set_index("row_id")
    dev = ft.origins(trained.split("dev")).set_index("row_id")
    sources: dict[pd.Timestamp, str] = {}
    for rid, t in dev["ts"].items():
        want, source = _expected_naive(pd.Timestamp(t), cnt, profile)
        sources[pd.Timestamp(t)] = source
        got = float(base.loc[rid, "prediction"])
        if source == "profile":
            assert got == pytest.approx(want, rel=1e-12, abs=1e-9)
        else:
            assert got == want, (t, source)  # the value itself, never a blend of neighbours
        assert bool(base.loc[rid, "fallback"]) is (source != "lag_168h")
        needs = [t - lag * HOUR for lag in ft.REQUIRED_LAGS]
        missing = any(n not in cnt for n in needs)
        assert bool(comp.loc[rid, "fallback"]) is missing, t
        if missing:  # the comparison model answers with the same fixed rule
            assert float(comp.loc[rid, "prediction"]) == got
        assert float(comp.loc[rid, "prediction"]) >= 0.0
    # the fixture's gaps exercise every step, across the split boundary and the Sunday-Monday boundary
    assert bool(comp.loc["2012-05-01T00", "fallback"])  # 1h lag = last train hour, missing
    assert bool(comp.loc["2012-05-14T02", "fallback"])  # 1h lag = Monday 01:00, missing
    assert bool(comp.loc["2012-05-14T22", "fallback"])  # 24h lag = Sunday 22:00, missing
    assert sources[T("2012-05-21 00:00")] == "lag_336h"  # Monday 00:00, last week's Monday in the gap
    assert sources[T("2012-05-20 22:00")] == "lag_336h"  # Sunday 22:00
    assert sources[T("2012-05-07 05:00")] == "profile"  # both seasonal lags missing
    assert not bool(comp.loc["2012-05-14T03", "fallback"])  # 1h lag observed: the model answers

    # the Predictor applies the same rule to requests; a missing hour stays null in the request
    pred_b, pred_h = trained.predictors["baseline"], trained.predictors["hgb"]
    t = T("2012-05-21 00:00")
    req = _request(trained, t)
    slot = {e["ts"]: k for k, e in enumerate(req["history"])}
    k168, k336 = slot[canonical_time(t - 168 * HOUR)], slot[canonical_time(t - 336 * HOUR)]
    assert req["history"][k168]["cnt"] is None and req["history"][k168]["temp"] is None
    for p in (pred_b, pred_h):
        out = p.predict([req])[0]
        assert out == {"target_time": canonical_time(t), "prediction": cnt[t - 336 * HOUR], "fallback": True}
    # never interpolated: the hours next to the missing one do not matter, only the rule's own hour
    near = copy.deepcopy(req)
    for k in (k168 - 1, k168 + 1):
        near["history"][k]["cnt"] = 777.0
    assert pred_b.predict([near]) == pred_b.predict([req])
    # both seasonal hours missing: the train profile of the target's (weekday, hour) cell
    none = copy.deepcopy(req)
    none["history"][k336]["cnt"] = None
    out = pred_b.predict([none])[0]
    assert out["fallback"] and out["prediction"] == pytest.approx(profile[(1, 0)], rel=1e-12)
    assert pred_h.predict([none])[0] == out
    # a missing 1h lag on Monday 00:00 (Sunday 23:00 not observed) sends the comparison model to the rule
    t2 = T("2012-05-28 00:00")
    req2 = _request(trained, t2)
    assert not pred_h.predict([req2])[0]["fallback"]
    req2["history"][-1] = {**req2["history"][-1], **dict.fromkeys(("cnt", *ft.WEATHER))}
    out2 = pred_h.predict([req2])[0]
    assert out2 == {"target_time": canonical_time(t2), "prediction": cnt[t2 - 168 * HOUR], "fallback": True}
    # hours absent from the history are the same as null hours
    short = {**req2, "history": [e for e in req2["history"] if e["cnt"] is not None]}
    assert pred_h.predict([short]) == [out2]
    # the model file records the rule
    doc = json.loads((trained.work / "model" / "hgb" / "fallback.json").read_text())
    assert doc["rule"] == naive.FALLBACK_RULE and doc["steps"] == ["lag_168h", "lag_336h", "profile"]
    assert trained.manifest("hgb").inference_config["fallback_rule"] == naive.FALLBACK_RULE


# --------------------------------------------------------------------------- U03-S4


def test_rolling_origin_report_has_block_ci_slices_and_coverage(trained: Trained) -> None:
    contract = _evaluation_contract()
    dev = trained.split("dev")
    evaluable = dev[~dev["target_missing"]].set_index("row_id")
    days = evaluable["ts"].dt.strftime("%Y-%m-%d")
    reports = {m: trained.report(m) for m in MODELS}
    errors: dict[str, pd.Series] = {}
    for model_dir, rep in reports.items():
        pred = trained.dev_predictions(model_dir)
        assert list(pred.columns) == ["row_id", "prediction", "fallback"]  # no target next to predictions
        assert set(pred["row_id"]) == set(evaluable.index)  # every evaluable dev hour once, nothing else
        assert not set(pred["row_id"]) & set(dev.loc[dev["target_missing"], "row_id"])
        p = pred.set_index("row_id")["prediction"]
        err = (p - evaluable.loc[p.index, "cnt"]).astype(float)
        errors[model_dir] = err
        assert rep["scheme"]["kind"] == "rolling_origin" and rep["scheme"]["horizon_hours"] == 1
        assert rep["primary_metric"] == "mae"
        mae, rmse = rep["metrics"]["mae"], rep["metrics"]["rmse"]
        assert mae["value"] == pytest.approx(float(err.abs().mean()), rel=1e-12)
        assert rmse["value"] == pytest.approx(float(np.sqrt((err**2).mean())), rel=1e-12)
        for m in (mae, rmse):
            assert m["method"] == "block_bootstrap" and m["block"] == "day"
            assert m["resamples"] == contract.ci.resamples and m["level"] == contract.ci.level
            assert m["ci_low"] < m["value"] < m["ci_high"]
            assert m["status"] == "ok" and m["reasons"] == []
        assert rep["day_blocks"] == days.nunique() >= contract.min_samples.time_blocks
        # coverage of the targets that cannot be evaluated
        cov = rep["coverage"]
        assert cov["dev_grid_hours"] == len(dev)
        assert cov["missing_target_hours"] == int(dev["target_missing"].sum()) >= len(tf.WEEK_BOUNDARY_GAP)
        assert cov["evaluable_hours"] == len(pred) == len(dev) - cov["missing_target_hours"]
        assert cov["coverage"] == pytest.approx(len(pred) / len(dev))
        # error by weekday and by hour, recomputed from the split calendar
        cal = evaluable.loc[p.index]
        for key, rows in (("by_weekday", "weekday"), ("by_hour", "hr")):
            got = {int(r[rows]): r for r in rep[key]}
            assert sum(r["n"] for r in rep[key]) == len(pred)
            assert len(got) == (7 if rows == "weekday" else 24)
            for v, r in got.items():
                e = err[cal[rows].astype(int).to_numpy() == v]
                assert r["n"] == len(e) and r["mae"] == pytest.approx(float(e.abs().mean()), rel=1e-12)
        # the contract's slices; weekend has fewer than 30 day blocks on this fixture -> inconclusive
        assert set(rep["slices"]) == {s.name for s in contract.slices}
        hr = cal["hr"].astype(int)
        expected_rows = {
            "night": hr.between(0, 5),
            "morning_peak": hr.between(6, 9),
            "daytime": hr.between(10, 15),
            "evening_peak": hr.between(16, 19),
            "late": hr.between(20, 23),
            "weekend": cal["workingday"].astype(int) == 0,
        }
        for name, mask in expected_rows.items():
            s = rep["slices"][name]
            assert s["n"] == int(mask.sum())
            assert s["mae"]["value"] == pytest.approx(float(err[mask.to_numpy()].abs().mean()), rel=1e-12)
            assert s["day_blocks"] == days.loc[p.index][mask.to_numpy()].nunique()
            if s["day_blocks"] < contract.min_samples.time_blocks:
                assert s["status"] == "inconclusive" and any("time_blocks" in r for r in s["reasons"])
            else:
                assert s["status"] == "ok"
        assert rep["slices"]["weekend"]["status"] == "inconclusive"
        assert rep["slices"]["daytime"]["status"] == "ok"
        # fallback accounting
        fb = rep["fallback"]
        assert fb["rows"] == int(pred["fallback"].sum()) > 0
        assert sum(fb["sources"].values()) == len(pred)
        # aggregates only: no list as long as the dev rows
        assert all(len(v) <= 24 for v in rep.values() if isinstance(v, list))
    comp = reports["hgb"]["comparison"]
    delta = float(errors["baseline"].abs().mean() - errors["hgb"].abs().mean())
    assert comp["baseline"] == "seasonal-naive" and comp["delta"]["value"] == pytest.approx(delta, rel=1e-9)
    assert comp["delta"]["ci_low"] <= comp["delta"]["value"] <= comp["delta"]["ci_high"]
    assert "baseline MAE - candidate MAE" in comp["orientation"]
    assert "comparison" not in reports["baseline"]

    # the trusted-side join (evaldata) gives the same rows, targets, slices and day blocks
    d = dev_inputs(trained.root, "baseline", contract)
    assert d.source == trained.work / "predictions" / "baseline" / "dev.parquet"
    assert np.array_equal(d.y_true, evaluable.loc[d.row_ids, "cnt"].to_numpy(dtype=float))
    assert np.array_equal(d.blocks, days.loc[d.row_ids].to_numpy())
    assert {k: int(v.sum()) for k, v in d.slices.items()} == {
        k: v["n"] for k, v in reports["baseline"]["slices"].items()
    }
    assert float(np.mean(np.abs(d.scores - d.y_true))) == pytest.approx(
        reports["baseline"]["metrics"]["mae"]["value"]
    )

    # too few day blocks never passes: a ten-day dev window is inconclusive (with a value)
    grid = ft.Grid.from_frames([trained.features("train"), trained.features("dev")])
    rows = ft.origins(trained.features("dev"))
    rows = rows[rows["ts"] < T("2012-05-11 00:00")].reset_index(drop=True)
    pos = grid.positions(rows["ts"])
    w, wx = grid.windows(pos)
    pred_b, fb_b, src_b = load_dir("seasonal-naive", trained.work / "model" / "baseline").predict(
        w, wx, grid.calendar[pos]
    )
    small = rolling_origin_report(
        model_id="seasonal-naive",
        model_dir="baseline",
        y_true=rows["cnt"].to_numpy(dtype=float),
        prediction=pred_b,
        fallback=fb_b,
        source=src_b,
        origin_ts=rows["ts"],
        calendar=grid.calendar[pos],
        coverage={},
        contract=contract,
        seed=0,
    )
    assert small["day_blocks"] == 10
    assert (
        small["metrics"]["mae"]["status"] == "inconclusive" and small["metrics"]["mae"]["value"] is not None
    )
    assert any("min_samples.time_blocks 30" in r for r in small["metrics"]["mae"]["reasons"])

    # the CI resamples whole days: reordering the hours inside each day leaves it unchanged, while
    # moving the day boundaries (same rows, same errors, origins relabelled by +12h) changes it; a
    # row-level bootstrap would be unaffected by both
    rows = ft.origins(trained.features("dev"))
    pos = grid.positions(rows["ts"])
    w, wx = grid.windows(pos)
    pred_b, fb_b, src_b = load_dir("seasonal-naive", trained.work / "model" / "baseline").predict(
        w, wx, grid.calendar[pos]
    )

    def dev_report(order: np.ndarray, shift: pd.Timedelta = pd.Timedelta(0)) -> dict[str, Any]:
        return rolling_origin_report(
            model_id="seasonal-naive",
            model_dir="baseline",
            y_true=rows["cnt"].to_numpy(dtype=float)[order],
            prediction=pred_b[order],
            fallback=fb_b[order],
            source=src_b[order],
            origin_ts=(rows["ts"] + shift).iloc[order].reset_index(drop=True),
            calendar=grid.calendar[pos][order],
            coverage={},
            contract=contract,
            seed=0,
        )

    natural = np.arange(len(rows))
    ref = dev_report(natural)
    assert ref["metrics"]["mae"]["ci_low"] == reports["baseline"]["metrics"]["mae"]["ci_low"]
    rng = np.random.default_rng(21)
    day_of = rows["ts"].dt.strftime("%Y-%m-%d").to_numpy()
    within = np.concatenate([rng.permutation(np.flatnonzero(day_of == d)) for d in np.unique(day_of)])
    assert not np.array_equal(within, natural)
    shuffled = dev_report(within)
    shifted = dev_report(natural, pd.Timedelta(hours=12))
    for name in ("mae", "rmse"):
        a, b, c = ref["metrics"][name], shuffled["metrics"][name], shifted["metrics"][name]
        assert b["ci_low"] == pytest.approx(a["ci_low"], rel=1e-12)
        assert b["ci_high"] == pytest.approx(a["ci_high"], rel=1e-12)
        assert c["value"] == pytest.approx(a["value"], rel=1e-12)  # same rows and errors
        assert (c["ci_low"], c["ci_high"]) != pytest.approx((a["ci_low"], a["ci_high"]), rel=1e-6)
    assert shifted["day_blocks"] == ref["day_blocks"] + 1
    # slice definitions are parsed strictly, never evaluated
    cal = np.array([[2, 1, 5, h, 0, 1, 1] for h in range(24)], dtype=float)
    assert slice_mask("hr in 6-9", cal).sum() == 4 and slice_mask("workingday == 0", cal).sum() == 0
    for bad in ("hr in 0-5 or True", "__import__('os')", "temp == 1", "cnt in 0-5"):
        with pytest.raises(ValueError):
            slice_mask(bad, cal)


# --------------------------------------------------------------------------- U03-S5


@pytest.mark.slow
@pytest.mark.timeout(900)
def test_pipeline_trains_baseline_and_comparison_with_mlflow_evidence(tmp_path: Path) -> None:
    root = tf.make_project(tmp_path)
    spec_deps = stage_deps(root, CASE)
    package = {str(p.relative_to(ROOT)) for p in (ROOT / PKG).glob("*.py")}
    for name in ("train", "predict_dev"):
        assert set(STAGE_DEPS[name]) <= set(spec_deps[name]["deps"])
    assert "contracts/cases/forecast_demo/evaluation.yaml" in spec_deps["train"]["deps"]
    # freezing, serving, request building and trusted-side evaluation inputs are not training inputs
    not_train = {f"{PKG}/{m}.py" for m in ("candidate", "predictor", "evaldata", "builder")}
    assert package - set(spec_deps["train"]["deps"]) == not_train
    params = yaml.safe_load((root / "pipelines" / CASE / "params.yaml").read_text())
    assert params["lagged_inputs"] == list(ft.WEATHER) and params["train"]["seed"] == 0

    rec = run(root, CASE)
    assert rec["exit_code"] == 0, rec["stderr_tail"]
    assert rec["ran"] == ["validate", "split", "features", "train", "predict_dev"]

    paths = FactoryPaths(root)
    work = paths.work / CASE
    store = tf.local_store(root)
    train_split = pd.read_parquet(paths.data / "splits" / CASE / "train.parquet")
    dev_split = pd.read_parquet(paths.data / "splits" / CASE / "dev.parquet")
    observed = train_split[~train_split["target_missing"]]
    cnt = _cnt_at(pd.concat([train_split, dev_split]))
    with_lags = sum(all(t - lag * HOUR in cnt for lag in ft.REQUIRED_LAGS) for t in observed["ts"])
    fit_rows = {"baseline": len(observed), "hgb": with_lags}
    runs = {}
    for model_dir, model_id in MODELS.items():
        doc = json.loads((work / "model" / model_dir / "train.json").read_text())
        found = store.find_runs(TAG_TRIAL, doc["trial_key"])
        assert [r.run_id for r in found] == [doc["mlflow_run_id"]]
        r = found[0]
        runs[model_dir] = r
        assert r.status == "FINISHED" and r.experiment == "forecast_demo"
        assert r.tags[TAG_BASELINE] == ("true" if model_dir == "baseline" else "false")
        assert r.params["model_id"] == model_id and r.params["fit_rows"] == str(fit_rows[model_dir])
        assert r.params["fallback_rule"] == naive.FALLBACK_RULE and r.params["min_lag_hours"] == "1"
        assert r.metrics["dev.mae.ci_low"] <= r.metrics["dev.mae"] <= r.metrics["dev.mae.ci_high"]
        assert r.metrics["dev.rmse"] >= r.metrics["dev.mae"] > 0
        assert r.metrics["dev.rows"] == float(int((~dev_split["target_missing"]).sum()))
        assert r.tags["dev.mae.status"] == "ok"
        assert r.metrics["resource.wall_seconds"] >= 0
        for split_name in ("train", "dev"):
            assert r.tags[f"factory.dataset.forecast-features.{split_name}"] == digest_file(
                work / "features" / f"{split_name}.parquet"
            )
        art = Path(store.client.get_run(r.run_id).info.artifact_uri.removeprefix("file://"))
        for name, digest in doc["artifacts"].items():
            assert r.params[f"artifact.{name}"] == digest == digest_file(art / "model" / name)
            assert digest_file(work / "model" / model_dir / name) == digest
        assert digest_file(art / "report" / "dev_report.json") == doc["dev_report"]["digest"]
        assert (art / "model" / "signature.json").is_file()
        pred = pd.read_parquet(work / "predictions" / model_dir / "dev.parquet")
        assert list(pred.columns) == ["row_id", "prediction", "fallback"]
        assert pred["row_id"].tolist() == dev_split.loc[~dev_split["target_missing"], "row_id"].tolist()
        assert pred["prediction"].dtype == np.float64 and (pred["prediction"] >= 0).all()
        assert pred["fallback"].dtype == bool
    assert runs["baseline"].run_id != runs["hgb"].run_id
    assert "dev.delta_mae" in runs["hgb"].metrics and "dev.delta_mae" not in runs["baseline"].metrics

    # a cache hit is not a new training run: nothing re-runs and MLflow has the same two runs
    again = run(root, CASE)
    assert again["exit_code"] == 0 and again["ran"] == [], again
    # a forced re-train in a new process reproduces the same bytes and reuses the same run
    before = {m: json.loads((work / "model" / m / "train.json").read_text()) for m in MODELS}
    env = {**os.environ, "FACTORY_PROJECT_ROOT": str(root)}
    proc = subprocess.run(
        [sys.executable, "-m", "mlops_factory.pipelines.stage", "train", "--case", CASE],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    for model_dir, r in runs.items():
        doc = json.loads((work / "model" / model_dir / "train.json").read_text())
        assert doc["artifacts"] == before[model_dir]["artifacts"] and doc["mlflow_run_reused"] is True
        assert doc["dev_report"] == before[model_dir]["dev_report"]
        assert [x.run_id for x in store.find_runs(TAG_TRIAL, doc["trial_key"])] == [r.run_id]


def test_logged_hyperparameters_are_the_applied_ones(trained: Trained, tmp_path: Path) -> None:
    """Regression (U03 review): unknown `train.hgb` keys (e.g. `max_depth`, `early_stopping`) gave a
    new trial key and MLflow `hp.*` params while the estimator never received them."""
    from mlops_factory.cases.forecast_demo import hgb

    doc = trained.doc("hgb")
    model = load_dir("hgb-lag", trained.work / "model" / "hgb").model  # type: ignore[attr-defined]
    applied = model.get_params()
    run = tf.local_store(trained.root).get_run(doc["mlflow_run_id"])
    logged = {k.removeprefix("hp."): v for k, v in run.params.items() if k.startswith("hp.")}
    # every logged hyperparameter is a parameter of the fitted estimator with the logged value, and
    # every configurable one is logged
    assert set(logged) == set(doc["params"]) == {*hgb.DEFAULTS, *hgb.FIXED}
    for key, value in doc["params"].items():
        assert applied[key] == value and type(applied[key]) is type(value), key
        rendered = (
            ("true" if value else "false")
            if isinstance(value, bool)
            else repr(value)
            if isinstance(value, float)
            else str(value)
        )
        assert logged[key] == rendered, key  # the adapter's rendering of the applied value
    assert applied["random_state"] == doc["seed"] == int(run.params["seed"])
    assert trained.manifest("hgb").inference_config["preprocess_version"] == ft.PREPROCESS_VERSION

    # anything that would not be applied as logged is refused before reading, fitting or recording
    root = _copy(trained, tmp_path)
    work = tf.work(root)
    shutil.rmtree(work / "model")
    store = _fresh_store(tmp_path)
    p = tf.params(root)
    bad_hgb = (
        {"max_depth": 2},
        {"early_stopping": True},
        {"early_stopping": False},  # fixed, not configurable
        {"max_iter": "300"},
        {"max_iter": 300.0},
        {"max_iter": True},
        {"learning_rate": 0},
        {"learning_rate": float("nan")},
        {"loss": "quantile"},
    )
    for extra in bad_hgb:
        bad = copy.deepcopy(p)
        bad["train"]["hgb"].update(extra)
        with pytest.raises(hgb.HyperparameterError):
            fp.train(root, work, bad, tracking=store)
    for train_block in (
        {**p["train"], "n_estimators": 10},
        {**p["train"], "seed": -1},
        {**p["train"], "seed": "0"},
    ):
        with pytest.raises(hgb.HyperparameterError):
            fp.train(root, work, {**p, "train": train_block}, tracking=store)
    assert not (work / "model").exists()
    assert store.client.get_experiment_by_name("forecast_demo") is None
    # normalization is explicit: an integer learning rate is applied (and logged) as the float
    assert hgb.resolve_params({"learning_rate": 1})["learning_rate"] == 1.0


def test_stage_code_is_tracked_by_deps_and_trial_key(
    trained: Trained, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression (U03 review): the dev report's metric and bootstrap code (and other shared modules)
    were neither stage deps nor part of the code digest: an edit kept the trial key, so the next run met
    the old MLflow run with different metrics (TrackingConflict) and the stage cache replayed the old
    report."""
    from mlops_factory.cases.forecast_demo import NOT_VALUE_CODE
    from mlops_factory.evaluation import bootstrap

    # every project module a stage process loads is a stage dependency, generic stage code, or declared
    # as computing no written or logged value
    root = _copy(trained, tmp_path)
    script = (
        "import json, sys\n"
        "from mlops_factory.pipelines import stage\n"
        "stage.main([sys.argv[1], '--case', 'forecast_demo'])\n"
        "mods = [getattr(m, '__file__', None) for n, m in list(sys.modules.items())\n"
        "        if n.startswith('mlops_factory')]\n"
        "print('MODULES=' + json.dumps(sorted(f for f in mods if f)))\n"
    )
    roots = {"train": root, "predict_dev": tmp_path / "proj-predict"}
    shutil.copytree(trained.root, roots["predict_dev"], symlinks=True)  # the two processes run at once
    procs = {
        name: subprocess.Popen(
            [sys.executable, "-c", script, name],
            cwd=roots[name],
            env={**os.environ, "FACTORY_PROJECT_ROOT": str(roots[name])},
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for name in ("train", "predict_dev")
    }
    loaded: dict[str, set[str]] = {}
    for name, proc in procs.items():
        out, err = proc.communicate(timeout=600)
        assert proc.returncode == 0, err[-2000:]
        files = json.loads(out.split("MODULES=", 1)[1])
        loaded[name] = {str(Path(f).resolve().relative_to(ROOT)) for f in files}
    for name, files in loaded.items():
        allowed = {*fp.GENERIC_CODE, *STAGE_DEPS[name], *NOT_VALUE_CODE}
        assert files - allowed == set(), (name, sorted(files - allowed))
    for rel in (
        "evaluation/metrics.py",
        "evaluation/bootstrap.py",
        "interfaces/cases.py",
        "canonical.py",
        "skops_io.py",
    ):
        assert f"src/mlops_factory/{rel}" in STAGE_DEPS["train"], rel
    assert set(STAGE_DEPS["predict_dev"]) <= set(STAGE_DEPS["train"])

    # behaviour: an edit of the bootstrap code is a new trial (new key, new run, new report), not a
    # conflict with the old run
    work = tf.work(root)
    store = _fresh_store(tmp_path)
    first = fp.train(root, work, tf.params(root), tracking=store)
    target = root / "src" / "mlops_factory" / "evaluation" / "bootstrap.py"
    target.write_text(target.read_text() + "\n# edited: blocks of one day\n")
    monkeypatch.setattr(bootstrap, "default_block_length", lambda units: 1)
    second = fp.train(root, work, tf.params(root), tracking=store)
    for model_dir in MODELS:
        a, b = first[model_dir], second[model_dir]
        assert a["code_digest"] != b["code_digest"] and a["trial_key"] != b["trial_key"]
        assert b["mlflow_run_reused"] is False and a["mlflow_run_id"] != b["mlflow_run_id"]
        assert a["dev_report"]["digest"] != b["dev_report"]["digest"]
        assert a["artifacts"] == b["artifacts"]  # the model itself did not change
        for doc in (a, b):
            assert [r.run_id for r in store.find_runs(TAG_TRIAL, doc["trial_key"])] == [doc["mlflow_run_id"]]


# --------------------------------------------------------------------------- U03-S6


def test_frozen_candidate_loads_with_the_interface_schemas(trained: Trained, tmp_path: Path) -> None:
    from mlops_factory.serving.loader import load_predictor

    store = tf.local_store(trained.root)
    ids, requests = tf.dev_requests(trained.root, 40)
    for model_dir, digest in trained.frozen.items():
        model_id = MODELS[model_dir]
        check = verify_candidate(trained.paths, digest, data=True)
        assert check.ok, check.problems
        man = trained.manifest(model_dir)
        assert man.input_schema == digest_json(input_schema(CASE))
        assert man.output_schema == digest_json(output_schema(CASE))
        bundle = object_dir(trained.paths.objects, bundle_object_digest(man))
        assert json.loads((bundle / "schema" / "input.json").read_text()) == input_schema(CASE)
        assert json.loads((bundle / "schema" / "output.json").read_text()) == output_schema(CASE)
        art = {a.path: a for a in man.artifacts}
        if model_id == "hgb-lag":
            assert set(art) == {"model/model.skops", "model/fallback.json", "transform/preprocess.json"}
            assert art["model/model.skops"].loader == "skops" and art["model/model.skops"].trusted_types == [
                TREE
            ]
            assert art["model/fallback.json"].loader == "json"
        else:
            assert set(art) == {"model/model.json", "transform/preprocess.json"}
        files = [p for p in (bundle / "artifacts").rglob("*") if p.is_file()]
        assert {p.suffix for p in files} <= {".json", ".skops"}  # no pickle/joblib anywhere
        cfg = man.inference_config
        assert cfg["horizon_hours"] == 1 and cfg["history_hours"] == 336 and cfg["prediction_floor"] == 0.0
        assert (
            cfg["fallback_rule"] == naive.FALLBACK_RULE
            and cfg["dev_mae"] == trained.doc(model_dir)["dev_metrics"]["mae"]["value"]
        )
        mv = store.get_model_version(f"forecast_demo-{model_id}", int(man.run.mlflow_model_version or 0))
        assert mv.run_id == man.run.mlflow_run_id == trained.doc(model_dir)["mlflow_run_id"]

        pred = resolve_loader(CASE)(bundle, man)  # the loader serving and batch use
        assert isinstance(pred, Predictor)
        info = pred.info
        assert info.case == CASE and info.candidate == digest == man.content_digest()
        assert info.model_id == model_id and info.model_version == mv.version
        assert info.input_schema == man.input_schema and info.output_schema == man.output_schema
        assert info.max_batch == input_schema(CASE)["max_batch"]
        pred.warmup()
        out = pred.predict(requests)
        fields = output_fields(CASE)
        types = {"str": str, "float": float, "bool": bool}
        for req, o in zip(requests, out, strict=True):
            assert list(o) == list(fields)
            assert all(type(o[k]) is types[v] for k, v in fields.items())
            assert o["target_time"] == req["origin"] and parse_time(o["target_time"]) == parse_time(
                req["origin"]
            )
            assert o["prediction"] >= 0.0
        json.dumps(out, allow_nan=False)
        dev = trained.dev_predictions(model_dir).set_index("row_id")
        assert [o["prediction"] for o in out] == dev.loc[ids, "prediction"].tolist()

        served = load_predictor(trained.paths, digest)  # S01: identity checks against the manifest
        assert served.warmed and served.manifest == man and served.predictor.info == info
        assert served.predictor.predict(requests) == out

        # a damaged copy, a changed schema file or a candidate of another case does not load
        broken = tmp_path / f"bundle-{model_dir}"
        shutil.copytree(bundle, broken)
        for p in broken.rglob("*"):
            p.chmod(0o755 if p.is_dir() else 0o644)
        target = broken / "artifacts" / "transform" / "preprocess.json"
        target.write_bytes(target.read_bytes().replace(b"336", b"337"))
        with pytest.raises(PredictorLoadError):
            resolve_loader(CASE)(broken, man)
        shutil.copy(bundle / "artifacts" / "transform" / "preprocess.json", target)
        schema = broken / "schema" / "input.json"
        schema.write_text(json.dumps({**input_schema(CASE), "max_batch": 512}))
        with pytest.raises(PredictorLoadError):
            resolve_loader(CASE)(broken, man)
        other = CandidateManifest.model_validate({**man.model_dump(), "case": "fraud_demo"})
        with pytest.raises(PredictorLoadError):
            resolve_loader(CASE)(bundle, other)


def test_invalid_requests_are_rejected(trained: Trained) -> None:
    t = T("2012-05-22 08:00")  # a Tuesday
    good = _request(trained, t)
    hist = good["history"]
    origin_entry = {**hist[-1], "ts": canonical_time(t)}
    later = {**hist[-1], "ts": canonical_time(t + 2 * HOUR)}
    earlier = {**hist[0], "ts": canonical_time(t - 337 * HOUR)}

    def cal(**kw: Any) -> dict[str, Any]:
        return {**good, "calendar": {**good["calendar"], **kw}}

    def entry(k: int, **kw: Any) -> dict[str, Any]:
        return {**good, "history": [dict(e, **kw) if i == k else e for i, e in enumerate(hist)]}

    cases: list[tuple[dict[str, Any], str, str]] = [
        # history at or after the origin (rule F1)
        ({**good, "history": [*hist[1:], origin_entry]}, "history", "at or after the origin"),
        ({**good, "history": [*hist[1:], later]}, "history", "at or after the origin"),
        # calendar of another hour than the origin (rule F3), or internally inconsistent
        (cal(hr=9), "calendar", "does not match the origin"),
        (cal(weekday=3), "calendar", "does not match the origin"),
        (cal(mnth=6), "calendar", "does not match the origin"),
        (cal(yr=0), "calendar", "does not match the origin"),
        (cal(workingday=2), "calendar", "outside 0..1"),
        (cal(workingday=0), "calendar", "workingday disagrees with weekday/holiday"),
        (cal(holiday=1), "calendar", "workingday disagrees with weekday/holiday"),
        (cal(season=7), "calendar", "outside 1..4"),
        (cal(hr=True), "calendar", "must be an integer"),
        (cal(hr=8.0), "calendar", "must be an integer"),
        (cal(temp=0.5), "calendar", "unexpected field"),
        (
            {**good, "calendar": {k: v for k, v in good["calendar"].items() if k != "holiday"}},
            "calendar",
            "missing field",
        ),
        ({**good, "calendar": [8]}, "calendar", "must be an object"),
        # horizon other than 1h
        ({**good, "horizon_hours": 2}, "horizon_hours", "must be 1"),
        ({**good, "horizon_hours": 0}, "horizon_hours", "must be 1"),
        ({**good, "horizon_hours": "1"}, "horizon_hours", "must be an integer"),
        ({**good, "horizon_hours": True}, "horizon_hours", "must be an integer"),
        # duplicate or reversed times, entries outside the window, more than the limit
        ({**good, "history": [*hist[:100], hist[99], *hist[101:]]}, "history", "not strictly increasing"),
        ({**good, "history": list(reversed(hist))}, "history", "not strictly increasing"),
        ({**good, "history": [earlier, *hist[1:]]}, "history", "outside the 336-hour window"),
        ({**good, "history": [earlier, *hist]}, "history", "more than 336 entries"),
        (entry(3, ts="2012-05-08T08:30:00Z"), "history", "on the hour"),
        (entry(3, ts="2012-05-08 08:00"), "history", "UTC time string"),
        # entry values
        (entry(10, cnt=-123456.5), "history", "cnt must be null or a finite number >= 0"),
        (entry(10, cnt=float("nan")), "history", "cnt"),
        (entry(10, cnt=True), "history", "cnt"),
        (entry(10, cnt="12"), "history", "cnt"),
        (entry(10, weathersit=1.5), "history", "weathersit"),
        (entry(10, temp=float("inf")), "history", "temp"),
        (entry(10, casual=4), "history", "unexpected field"),
        (
            {**good, "history": [{k: v for k, v in e.items() if k != "hum"} for e in hist]},
            "history",
            "missing field",
        ),
        ({**good, "history": [*hist[:-1], 5]}, "history", "must be an object"),
        ({**good, "history": {"ts": hist[0]["ts"]}}, "history", "must be a list"),
        # origin
        ({**good, "origin": "2012-05-22T08:15:00Z"}, "origin", "on the hour"),
        ({**good, "origin": "2012-05-22 08:00:00"}, "origin", "UTC time string"),
        ({**good, "origin": 1337677200}, "origin", "UTC time string"),
        ({**good, "origin": "0001-01-01T05:00:00Z"}, "origin", "year outside 2011..2110"),
        ({**good, "origin": "0001-01-01T05:00:00Z", "history": []}, "origin", "year outside 2011..2110"),
        ({**good, "origin": "9999-12-31T23:00:00Z", "history": []}, "origin", "year outside 2011..2110"),
        # fields
        ({k: v for k, v in good.items() if k != "calendar"}, "calendar", "missing field"),
        ({k: v for k, v in good.items() if k != "history"}, "history", "missing field"),
        ({**good, "row_id": "2012-05-22T08"}, "row_id", "unexpected field"),
    ]
    for pred in trained.predictors.values():
        assert isinstance(pred, Predictor)
        for rec, field, error in cases:
            before = copy.deepcopy(rec)
            with pytest.raises(InvalidInput) as info:
                pred.predict([good, rec])
            errs = info.value.errors
            assert any(e["index"] == 1 and e["field"] == field and error in e["error"] for e in errs), (
                error,
                errs,
            )
            assert all(e["index"] == 1 for e in errs), errs  # the valid record is not blamed
            assert rec == before  # input not mutated
            assert "123456" not in str(info.value)  # values are not echoed
        with pytest.raises(InvalidInput):
            pred.predict([good] * (pred.info.max_batch + 1))
        with pytest.raises(InvalidInput):
            pred.validate(good)  # type: ignore[arg-type]  # one record, not a list
        with pytest.raises(InvalidInput):
            pred.validate(["not a record"])  # type: ignore[list-item]
        assert pred.predict([]) == []
        # ints for float fields are accepted and normalized; the record itself is unchanged
        as_int = {
            **good,
            "history": [dict(e, cnt=int(e["cnt"])) if e["cnt"] is not None else e for e in hist],
        }
        assert pred.validate([as_int])[0]["history"][-1]["cnt"] == float(hist[-1]["cnt"])
        assert pred.predict([as_int]) == pred.predict([good])
        # the other spelling of the same instants is the same request
        short = {
            **good,
            "origin": "2012-05-22T08:00:00Z",
            "history": [dict(e, ts=e["ts"].replace(".000000", "")) for e in hist],
        }
        assert pred.predict([short]) == pred.predict([good])
        # a consistent holiday on a weekday (holiday 1, workingday 0) is a valid calendar
        assert len(pred.predict([cal(holiday=1, workingday=0)])) == 1


def test_out_of_range_origin_is_rejected_per_record(trained: Trained) -> None:
    """Regression (U03 review): an origin in year 1 made `origin - 336h` overflow, which failed a
    whole batch chunk (`predictor_error:OverflowError`) and would answer 500 online."""
    from mlops_factory.batch.run import score_records

    good = _request(trained, T("2012-05-22 08:00"))
    bad = [
        {**good, "origin": "0001-01-01T05:00:00Z", "history": []},
        {**good, "origin": "0001-01-01T05:00:00Z"},
        {**good, "origin": "2010-12-31T23:00:00Z", "history": []},
        {**good, "origin": "9999-12-31T23:00:00Z", "history": []},
    ]
    for pred in trained.predictors.values():
        scored, failed = score_records(
            pred,
            [good, *bad, good],
            [f"r{i}" for i in range(6)],
            declared=frozenset(input_schema(CASE)["fields"][i]["name"] for i in range(4)),
            kinds=output_fields(CASE),
        )
        assert [rid for rid, _ in scored] == ["r0", "r5"]
        assert [f["row_id"] for f in failed] == ["r1", "r2", "r3", "r4"]
        assert all({e["field"] for e in f["errors"]} == {"origin"} for f in failed)
        assert scored[0][1] == pred.predict([good])[0]


# --------------------------------------------------------------------------- U03-S7


def test_predictor_on_built_requests_matches_dev_predictions(trained: Trained, tmp_path: Path) -> None:
    ids, requests = tf.dev_requests(trained.root)
    series = _series(trained)
    cnt = _cnt_at(series)
    by_id = series.set_index("row_id")
    assert len(requests) == int((~trained.split("dev")["target_missing"]).sum())
    # the requests follow F1–F3, read from the split alone
    for rid, req in zip(ids, requests, strict=True):
        t = by_id.loc[rid, "ts"]
        assert set(req) == {"origin", "horizon_hours", "calendar", "history"}
        assert req["origin"] == canonical_time(t) and req["horizon_hours"] == 1
        assert req["calendar"] == {c: int(by_id.loc[rid, c]) for c in FORECAST_CALENDAR}
        assert req["calendar"]["hr"] == t.hour
        times = [parse_time(e["ts"]) for e in req["history"]]
        assert len(times) == 336 and times[0] == t - 336 * HOUR and times[-1] == t - HOUR
        assert all(b - a == HOUR for a, b in itertools.pairwise(times))
        for e, ts in zip(req["history"], times, strict=True):
            key = pd.Timestamp(ts)
            assert e["cnt"] == cnt.get(key)  # null exactly where nothing was observed
            if e["cnt"] is None:
                assert all(e[w] is None for w in ft.WEATHER)
    # every dev prediction is reproduced by the Predictor on the built requests, in any batching
    for model_dir, pred in trained.predictors.items():
        dev = trained.dev_predictions(model_dir).set_index("row_id")
        out: list[dict[str, Any]] = []
        sizes = itertools.cycle([1, 7, 256, 33])
        i = 0
        while i < len(requests):
            n = next(sizes)
            out += pred.predict(requests[i : i + n])
            i += n
        assert [o["prediction"] for o in out] == dev.loc[ids, "prediction"].tolist(), model_dir
        assert [o["fallback"] for o in out] == dev.loc[ids, "fallback"].tolist(), model_dir
        assert [o["target_time"] for o in out] == [r["origin"] for r in requests]

    # batch inputs carry exactly the requests (Parquet round trip), so batch cannot see later values
    table = builder.batch_table(requests[:50], ids[:50])
    pq.write_table(table, tmp_path / "in.parquet")
    back = pq.read_table(tmp_path / "in.parquet").to_pylist()
    assert [{k: v for k, v in r.items() if k != "row_id"} for r in back] == requests[:50]
    assert [r["row_id"] for r in back] == ids[:50]
    # the builder reads nothing at or after the origin except the target hour's calendar
    rng = np.random.default_rng(13)
    for rid, req in zip(ids[::120], requests[::120], strict=False):
        t = by_id.loc[rid, "ts"]
        truncated = series[series["ts"] < t]
        target = series[series["ts"] == t].assign(
            cnt=np.nan, casual=np.nan, registered=np.nan, **dict.fromkeys(ft.WEATHER, np.nan)
        )
        assert builder.build_request(builder.series([pd.concat([truncated, target])]), t) == req
        noisy = series.copy()
        later = noisy["ts"] >= t
        noisy.loc[later, "cnt"] = rng.integers(0, 999, int(later.sum())).astype(float)
        noisy.loc[later, "temp"] = rng.uniform(0, 1, int(later.sum()))
        assert builder.build_request(builder.series([noisy]), t) == req
    with pytest.raises(builder.BuildError):  # a target hour without a calendar cannot be requested
        builder.build_request(builder.series([series]), T("2012-05-14 00:00"))


# --------------------------------------------------------------------------- U03-S8


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_ready(
    client: httpx.Client, proc: subprocess.Popen[bytes], timeout: float = 600.0
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        assert proc.poll() is None, f"worker exited early with {proc.returncode}"
        try:
            r = client.get("/readyz")
            if r.status_code == 200:
                body: dict[str, Any] = r.json()
                return body
        except httpx.TransportError:
            pass
        time.sleep(0.2)
    raise AssertionError("worker did not become ready")


@pytest.mark.timeout(900)
def test_online_records_and_batch_agree(trained: Trained, tmp_path: Path) -> None:
    from mlops_factory.batch.run import run_batch
    from mlops_factory.interfaces.batch import BatchRequest

    root = _copy(trained, tmp_path)
    paths = FactoryPaths(root)
    digest = trained.frozen["hgb"]
    all_ids, all_requests = tf.dev_requests(root)
    pick = [i for i, r in enumerate(all_ids) if r in ("2012-05-01T00", "2012-05-14T02", "2012-05-07T05")]
    pick += list(range(100, 112))
    ids = [all_ids[i] for i in pick]
    records = [all_requests[i] for i in pick]
    expected = trained.predictors["hgb"].predict(records)
    assert any(o["fallback"] for o in expected) and not all(o["fallback"] for o in expected)
    marker = "ZZMARKER3"
    bad = {**records[4], "origin": marker}

    port = _free_port()
    log = tmp_path / "worker.log"
    cmd = [sys.executable, "-m", "mlops_factory.serving.worker", "--candidate", digest, "--port", str(port)]
    with log.open("wb") as fh:
        proc = subprocess.Popen(
            cmd, stdout=fh, stderr=subprocess.STDOUT, env={**os.environ, "FACTORY_PROJECT_ROOT": str(root)}
        )
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=120.0) as client:
            ready = _wait_ready(client, proc)
            man = trained.manifest("hgb")
            assert ready["candidate"] == digest and ready["case"] == CASE
            assert ready["model_version"] == man.run.mlflow_model_version
            assert (ready["input_schema"], ready["output_schema"]) == (man.input_schema, man.output_schema)
            r = client.post("/v1/predict", json={"records": records}, headers={"Idempotency-Key": "u03-s8"})
            assert r.status_code == 200, r.text
            online = r.json()
            assert online["candidate"] == digest and online["predictions"] == expected
            replay = client.post(
                "/v1/predict", json={"records": records}, headers={"Idempotency-Key": "u03-s8"}
            )
            assert replay.status_code == 200 and replay.json() == online
            rejected = client.post("/v1/predict", json={"records": [bad]})
            assert rejected.status_code == 422
            assert {e["field"] for e in rejected.json()["errors"]} == {"origin"}
            future = {
                **records[5],
                "history": [
                    *records[5]["history"][1:],
                    {**records[5]["history"][-1], "ts": records[5]["origin"]},
                ],
            }
            assert client.post("/v1/predict", json={"records": [future]}).status_code == 422
    finally:
        proc.terminate()
        try:
            code = proc.wait(30)
        except subprocess.TimeoutExpired:
            proc.kill()
            code = proc.wait(10)
    assert code == 0, log.read_text()[-2000:]
    assert marker not in log.read_text()  # request values are not logged

    # S02: the request and one event per record were durable before the response
    conn = sqlite3.connect(paths.control_db)
    conn.row_factory = sqlite3.Row
    try:
        req = dict(
            conn.execute("SELECT * FROM prediction_requests WHERE idempotency_key='u03-s8'").fetchone()
        )
        events = [
            json.loads(x["event_json"]) for x in conn.execute("SELECT event_json FROM prediction_events")
        ]
    finally:
        conn.close()
    ok = sorted(
        (e for e in events if e["idempotency_key"] == "u03-s8"),
        key=lambda e: int(e["prediction_id"].rsplit(".", 1)[1]),  # `<attempt id>.<record index>`
    )
    assert req["state"] == "ok" and req["candidate"] == digest
    assert len(ok) == len(records) and [e["output"] for e in ok] == expected
    assert all(e["case"] == CASE and e["status"] == "ok" and e["candidate"] == digest for e in ok)
    assert all(set(e["feature_summary"]) <= {"horizon_hours"} for e in ok)  # no history in the record
    assert marker not in json.dumps(events)

    # S03: the batch job scores the same candidate with the same Predictor, chunked differently
    inp = tmp_path / "batch.parquet"
    pq.write_table(builder.batch_table(records, ids), inp)
    result = run_batch(paths, BatchRequest(case=CASE, candidate=digest, input_path=inp, chunk_rows=4))
    assert result.state == "completed" and result.failed_rows == 0 and result.output_manifest is not None
    bman = json.loads(result.output_manifest.read_text())
    out = pq.read_table(result.output_manifest.parent / bman["output_file"]).to_pylist()
    assert [o.pop("row_id") for o in out] == ids
    assert out == online["predictions"]  # identical values per record
    assert bman["candidate"] == digest and bman["model_version"] == online["model_version"]
    assert (bman["input_schema"], bman["output_schema"]) == (man.input_schema, man.output_schema)

    # the record the server rejects is a failed row in batch, with the same field
    dep = root / "contracts" / "cases" / CASE / "deployment.yaml"
    data = yaml.safe_load(dep.read_text())
    data["batch_max_failed_row_rate"] = 1.0
    dep.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
    mixed = tmp_path / "mixed.parquet"
    pq.write_table(builder.batch_table([records[0], future], ["ok1", "x1"]), mixed)
    failed = run_batch(paths, BatchRequest(case=CASE, candidate=digest, input_path=mixed))
    assert failed.state == "completed" and failed.failed_rows == 1 and failed.failed_manifest is not None
    entries = json.loads(failed.failed_manifest.read_text())["entries"]
    assert [e["row_id"] for e in entries] == ["x1"] and {x["field"] for x in entries[0]["errors"]} == {
        "history"
    }


# --------------------------------------------------------------------------- U03-S9


def test_smoke_forecast_runs_end_to_end(tmp_path: Path) -> None:
    env = {**os.environ, "FACTORY_PROJECT_ROOT": str(ROOT), "TMPDIR": str(tmp_path)}
    out = subprocess.run(
        [sys.executable, "-m", "mlops_factory.cli.main", "smoke", "--case", CASE, "--profile", "lite"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert out.returncode == 0, out.stderr[-3000:]
    report = json.loads(out.stdout[out.stdout.index("{") :])
    assert report["case"] == CASE and "not performance evidence" in report["data"]
    assert set(report["models"]) == set(MODELS)
    for model in report["models"].values():
        assert model["candidate"].startswith("sha256:") and isinstance(model["model_version"], int)
        assert model["predicted"] == tf.SMOKE_REQUESTS and 0 <= model["fallback"] <= tf.SMOKE_REQUESTS
        assert model["dev_mae_status"] == "ok"
    assert list(tmp_path.iterdir()) == []  # the temporary project was removed
