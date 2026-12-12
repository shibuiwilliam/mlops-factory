"""U02: fraud adapter — as-of history features, amount rule, class-weighted models, daily review cap,
Predictor, online/batch agreement and smoke.

Every project is a temporary copy built from this project's own generator with fixture parameters
(`mlops_factory.testing.fraud_demo.FIXTURE`; structure checks only, never performance evidence). One
trained-and-frozen project is built once per test session and shared read-only by the xdist workers;
tests that change anything copy it or build their own (replays). The pipeline scenario runs the real
pipeline workflow (Temporal); the others call the same stage functions in-process and record to a local
MLflow SQLite file. Expected values are computed independently in this file (pandas filters over the
split files), not by calling the code under test.
"""

from __future__ import annotations

import copy
import fcntl
import json
import math
import os
import shutil
import socket
import sqlite3
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from mlops_factory.canonical import canonical_bytes, digest_bytes, digest_file, digest_json
from mlops_factory.cases.fraud_demo import MODELS, STAGE_DEPS, models
from mlops_factory.cases.fraud_demo import features as ft
from mlops_factory.cases.fraud_demo import pipeline as fp
from mlops_factory.cases.fraud_demo import threshold as th
from mlops_factory.cases.fraud_demo.candidate import freeze_candidate, load_frozen
from mlops_factory.cases.fraud_demo.devmetrics import dev_metrics
from mlops_factory.cases.fraud_demo.evaldata import dev_inputs
from mlops_factory.cases.fraud_demo.predictor import FraudPredictor, features_of_records
from mlops_factory.cases.fraud_demo.requests import Builder
from mlops_factory.contracts.base import Unknown
from mlops_factory.contracts.contracts import BusinessContract, EvaluationContract
from mlops_factory.contracts.manifests import CandidateManifest
from mlops_factory.contracts.registry import load_document
from mlops_factory.data import validate as va
from mlops_factory.evaluation import metrics as lib
from mlops_factory.evaluation.thresholds import dev_row_ids_from_assignment, propose_thresholds
from mlops_factory.interfaces.batch import BatchRequest
from mlops_factory.interfaces.cases import (
    FRAUD_MAX_HISTORY,
    FRAUD_SCORE_DIRECTION,
    canonical_time,
    input_schema,
    output_fields,
    output_schema,
)
from mlops_factory.interfaces.predictor import InvalidInput, Predictor, PredictorLoadError, resolve_loader
from mlops_factory.lineage.freeze import bundle_object_digest, load_candidate, verify_candidate
from mlops_factory.objects import object_dir
from mlops_factory.paths import FactoryPaths
from mlops_factory.pipelines.runner import run
from mlops_factory.testing import fraud_demo as fraud_project
from mlops_factory.testing.pipeline_spec import stage_deps
from mlops_factory.tracking.mlflow_adapter import TAG_BASELINE, TAG_TRIAL, MlflowTracking

ROOT = Path(__file__).resolve().parents[2]
CASE = "fraud_demo"
PKG = "src/mlops_factory/cases/fraud_demo"
DAY = pd.Timedelta(days=1)
WINDOW = pd.Timedelta(days=30)
REQUEST, RESERVATION = "req-u02-test", "res-u02-test"


# --------------------------------------------------------------------------- shared trained project


@dataclass
class Trained:
    root: Path
    frozen: dict[str, str]  # model dir -> candidate digest
    _predictors: dict[str, FraudPredictor] = field(default_factory=dict)
    _store: list[MlflowTracking] = field(default_factory=list)

    @property
    def paths(self) -> FactoryPaths:
        return FactoryPaths(self.root)

    @property
    def store(self) -> MlflowTracking:
        if not self._store:
            self._store.append(fraud_project.local_store(self.root))
        return self._store[0]

    def doc(self, model_dir: str) -> dict[str, Any]:
        doc: dict[str, Any] = json.loads(
            (fraud_project.work(self.root) / "model" / model_dir / "train.json").read_text()
        )
        return doc

    def predictor(self, model_dir: str) -> FraudPredictor:
        if model_dir not in self._predictors:
            self._predictors[model_dir] = load_frozen(self.paths, self.frozen[model_dir])
        return self._predictors[model_dir]

    def dev_predictions(self, model_dir: str) -> pd.DataFrame:
        return pd.read_parquet(fraud_project.work(self.root) / "predictions" / model_dir / "dev.parquet")

    def copy(self, dest: Path) -> Path:
        root = dest / "proj"
        shutil.copytree(self.root, root, symlinks=True)
        return root


def _build_template(base: Path) -> dict[str, Any]:
    root = fraud_project.make_project(base)
    fraud_project.stage_inputs(root)
    store = fraud_project.local_store(root)
    fraud_project.train(root, store)
    frozen = {
        m: freeze_candidate(root, m, store, request_id=REQUEST, budget_reservation_id=RESERVATION).digest
        for m in MODELS
    }
    return {"root": str(root), "frozen": frozen}


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory) -> Trained:
    """One trained-and-frozen project per session: under xdist the workers share it (built once,
    under a lock) and use it read-only."""
    run_id = os.environ.get("PYTEST_XDIST_TESTRUNUID")
    if not run_id:
        doc = _build_template(tmp_path_factory.mktemp("u02"))
        return Trained(Path(doc["root"]), doc["frozen"])
    shared = tmp_path_factory.getbasetemp().parent / f"u02-template-{run_id}"
    shared.mkdir(exist_ok=True)
    with (shared / "lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        marker = shared / "template.json"
        if not marker.is_file():
            marker.write_text(json.dumps(_build_template(shared / "build")))
        doc = json.loads(marker.read_text())
    return Trained(Path(doc["root"]), doc["frozen"])


# --------------------------------------------------------------------------- independent expectations


def _splits(root: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    d = FactoryPaths(root).data / "splits" / CASE
    return tuple(  # type: ignore[return-value]
        pd.read_parquet(d / f"{n}.parquet")
        for n in ("train", "dev", "train_label_events", "dev_label_events")
    )


@dataclass
class Known:
    """The train+dev transactions and label events as plain pandas (the test's own view)."""

    tx: pd.DataFrame
    events: dict[str, pd.DataFrame]
    train: pd.DataFrame
    dev: pd.DataFrame

    @classmethod
    def of(cls, root: Path) -> Known:
        train, dev, ev_tr, ev_dv = _splits(root)
        ev = pd.concat([ev_tr, ev_dv], ignore_index=True).sort_values(["transaction_id", "version"])
        return cls(
            pd.concat([train, dev], ignore_index=True),
            {k: g for k, g in ev.groupby("transaction_id")},
            train,
            dev,
        )

    def label_at(self, tid: str, t: pd.Timestamp) -> tuple[int | None, pd.Timestamp | None]:
        g = self.events.get(tid)
        if g is None:
            return None, None
        seen = g[g["observed_at"] <= t]
        if seen.empty:
            return None, None
        last = seen.sort_values("version").iloc[-1]
        return int(last["label"]), last["observed_at"]

    def final_label(self, tid: str) -> int | None:
        g = self.events.get(tid)
        return None if g is None else int(g.sort_values("version").iloc[-1]["label"])

    def history(self, row: pd.Series, key: str) -> list[dict[str, Any]]:
        t = row["tx_time"]
        same = self.tx[
            (self.tx[key] == row[key]) & (self.tx["tx_time"] < t) & (self.tx["tx_time"] >= t - WINDOW)
        ]
        same = same.sort_values(["tx_time", "transaction_id"])
        out = []
        for _, e in same.iterrows():
            lab, seen = self.label_at(e["transaction_id"], t)
            out.append(
                {
                    "tx_time": canonical_time(e["tx_time"]),
                    "amount": float(e["amount"]),
                    "label": lab,
                    "label_observed_at": None if seen is None else canonical_time(seen),
                }
            )
        return out


def _expected_aggregates(entries: list[dict[str, Any]], t: pd.Timestamp, g: str) -> dict[str, int]:
    out: dict[str, int] = {}
    times = [pd.Timestamp(e["tx_time"]) for e in entries]
    for w in ft.COUNT_WINDOWS_DAYS:
        inside = [e for e, et in zip(entries, times, strict=True) if et >= t - w * DAY]
        out[f"{g}_n_{w}d"] = len(inside)
        out[f"{g}_cents_{w}d"] = sum(round(e["amount"] * 100) for e in inside)
    for w in ft.LABEL_WINDOWS_DAYS:
        inside = [e for e, et in zip(entries, times, strict=True) if et >= t - w * DAY]
        out[f"{g}_labeled_{w}d"] = sum(e["label"] is not None for e in inside)
        out[f"{g}_fraud_{w}d"] = sum(e["label"] == 1 for e in inside)
    return out


def _probe_positions(n_train: int, n_dev: int) -> list[int]:
    picks = {0, n_train - 1, n_train, n_train + n_dev - 1}
    picks.update(int(v) for v in np.linspace(0, n_train + n_dev - 1, 30).round())
    return sorted(picks)


def _per_day_reviews(scores: np.ndarray, days: np.ndarray, t: float) -> int:
    hit = scores >= t
    return int(pd.Series(days[hit]).value_counts().max()) if hit.any() else 0


def _dev_days(dev: pd.DataFrame) -> np.ndarray:
    return np.asarray(dev["tx_time"].dt.floor("D").astype("int64").to_numpy(), dtype=np.int64)


def _matured(known: Known, dev: pd.DataFrame) -> np.ndarray:
    """Matured dev labels (-1 when no label event exists), from the test's own view."""
    return np.array(
        [(lab if (lab := known.final_label(t)) is not None else -1) for t in dev["transaction_id"]]
    )


# --------------------------------------------------------------------------- U02-S1


def _tiny_history() -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    t = pd.Timestamp("2026-03-01T12:00:00Z")
    us = pd.Timedelta(microseconds=1)
    rows = [
        ("r0", t - WINDOW, "c1", "m1", 10.0),  # exactly 30 days earlier: inside
        ("r1", t - WINDOW - us, "c1", "m1", 20.0),  # one microsecond older: outside
        ("r2", t - us, "c1", "m1", 30.0),  # just before
        ("r3", t, "c1", "m2", 40.0),  # same instant, another transaction: not history
        ("r4", t, "c1", "m1", 50.0),  # the request
        ("r5", t - 2 * DAY, "c2", "m1", 5.0),  # another customer at the terminal
        ("r6", t + us, "c1", "m1", 60.0),  # later
    ]
    frame = pd.DataFrame(rows, columns=["row_id", "tx_time", "customer_id", "terminal_id", "amount"])
    events = pd.DataFrame(
        [
            ("r0", 1, t - 23 * DAY, 1),  # observed long before t
            ("r2", 1, t + us, 1),  # observed after t: unknown at t
            ("r5", 0, t, 1),  # observed exactly at t: known
            ("r5", 1, t + us, 2),  # its correction comes later: not used
            ("r6", 1, t + 7 * DAY, 1),
        ],
        columns=["transaction_id", "label", "observed_at", "version"],
    )
    return frame, events, t


def test_asof_features_use_only_the_past(trained: Trained) -> None:
    # boundaries of the window and of label visibility, on a hand-made history
    frame, events, t = _tiny_history()
    h = ft.prepare(frame, events)
    _, agg = ft.features_of(h)
    i = 4
    want = {
        "cust_n_1d": 1, "cust_n_7d": 1, "cust_n_30d": 2, "cust_cents_30d": 4000,
        "cust_labeled_30d": 1, "cust_fraud_30d": 1, "cust_labeled_14d": 0,
        "term_n_1d": 1, "term_n_7d": 2, "term_n_30d": 3,
        "term_labeled_30d": 2, "term_fraud_30d": 1, "term_labeled_14d": 1, "term_fraud_14d": 0,
    }  # fmt: skip
    assert {k: int(agg[k][i]) for k in want} == want
    request = Builder(h).request(i)
    assert [e["tx_time"] for e in request["customer_history"]] == [
        canonical_time(t - WINDOW),
        canonical_time(t - pd.Timedelta(microseconds=1)),
    ]
    assert [(e["label"], e["label_observed_at"]) for e in request["terminal_history"]] == [
        (1, canonical_time(t - 23 * DAY)),
        (0, canonical_time(t)),  # the later correction to 1 is not visible
        (None, None),  # observed one microsecond after t
    ]
    # the Predictor computes the same aggregates from the request alone
    x_req = features_of_records([request])
    x_vec, _ = ft.features_of(h, np.array([i]))
    assert np.array_equal(x_req, x_vec)

    # the shared project: vectorized aggregates equal a brute-force pandas computation
    inputs = fraud_project.history(trained.root)
    _, agg = ft.features_of(inputs.history)
    known = Known.of(trained.root)
    tx = known.tx
    for pos in _probe_positions(inputs.n_train, inputs.n_dev):
        row = tx.iloc[pos]
        assert inputs.history.row_id[pos] == row["row_id"]
        expected = {
            **_expected_aggregates(known.history(row, "customer_id"), row["tx_time"], "cust"),
            **_expected_aggregates(known.history(row, "terminal_id"), row["tx_time"], "term"),
        }
        assert {k: int(agg[k][pos]) for k in expected} == expected, pos

    # truncation invariance: rewriting everything after a cut changes no feature before it
    cut = tx["tx_time"].iloc[inputs.n_train + inputs.n_dev // 2]
    later = tx["tx_time"] > cut
    changed = tx.assign(
        amount=np.where(later, tx["amount"] * 10 + 1, tx["amount"]),
        terminal_id=np.where(later, "t-elsewhere", tx["terminal_id"]),
    )
    ev = pd.concat(list(known.events.values()), ignore_index=True)
    ev2 = ev.assign(label=np.where(ev["observed_at"] > cut, 1 - ev["label"], ev["label"]))
    h2 = ft.prepare(changed, ev2)
    x1, _ = ft.features_of(inputs.history)
    x2, _ = ft.features_of(h2)
    upto = (tx["tx_time"] <= cut).to_numpy()
    assert np.array_equal(x1[upto], x2[upto]) and not np.array_equal(x1[~upto], x2[~upto])

    # the train stage checked probe rows against requests built from the truncated data, and every
    # fitted train row and every dev row against its own as-of request
    probes = ft.probe_rows(inputs.n_train, inputs.n_dev)
    for model_dir in MODELS:
        doc = trained.doc(model_dir)
        assert doc["asof_check"] == {
            "probes": len(probes),
            "request_parity_rows": doc["fit"]["rows"] + inputs.n_dev,
            "status": "passed",
        }


def test_one_future_label_fails_the_leak_check(
    trained: Trained, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inputs = fraud_project.history(trained.root)
    h = inputs.history
    _, agg = ft.features_of(h)
    # a dev transaction whose terminal history holds a fraud label (one version) observed after its time
    single = (h.obs_us[:, 1] == ft.NO_OBS) if h.obs_us.shape[1] > 1 else np.ones(len(h), bool)
    chosen = entry = None
    for i in inputs.dev_idx[:200]:
        t = int(h.t_us[i])
        cand = np.flatnonzero(
            (h.terminal == h.terminal[i]) & (h.t_us < t) & (h.t_us >= t - 14 * ft.US_PER_DAY)
            & (h.label[:, 0] == 1) & (h.obs_us[:, 0] > t) & single
        )  # fmt: skip
        if cand.size:
            chosen, entry = int(i), int(cand[0])
            break
    assert chosen is not None and entry is not None, "the fixture has a fraud label observed after a dev row"
    probes = [chosen, *ft.probe_rows(inputs.n_train, inputs.n_dev)[:20].tolist()]
    assert ft.check_point_in_time(h, agg, probes) == len(probes)  # the real features pass

    # inject one future label: that single label version becomes visible just before the dev row
    leaky_obs = h.obs_us.copy()
    leaky_obs[entry, 0] = int(h.t_us[chosen]) - 1
    leaky = ft.History(h.row_id, h.t_us, h.customer, h.terminal, h.amount, leaky_obs, h.label)
    _, leaked = ft.features_of(leaky)
    assert int(leaked["term_fraud_14d"][chosen]) == int(agg["term_fraud_14d"][chosen]) + 1
    with pytest.raises(va.LeakageError) as info:
        ft.check_point_in_time(h, leaked, probes)
    assert str(h.row_id[chosen]) in str(info.value) and "term_fraud_14d" in str(info.value)

    # a label (a correction to 0) recorded as observed after that time changes no feature at that time
    w = fraud_project.work(trained.root)
    ev = pd.concat(
        [pd.read_parquet(w / "split" / n, columns=list(ft.EVENT_COLUMNS)) for n in fp.EVENT_FILES.values()]
    )
    when = pd.Timestamp(int(h.obs_us[entry, 0]) + 1, unit="us", tz="UTC")
    late = pd.DataFrame(
        [{"transaction_id": str(h.row_id[entry]), "label": 0, "observed_at": when, "version": 9}]
    )
    frame = ft.concat([pd.read_parquet(w / "features" / f"{s}.parquet") for s in ("train", "dev")])
    h_late = ft.prepare(frame, pd.concat([ev, late], ignore_index=True))
    _, agg_late = ft.features_of(h_late, np.array([chosen]))
    assert {k: int(v[0]) for k, v in agg_late.items()} == {k: int(v[chosen]) for k, v in agg.items()}

    # wired into training: a feature builder leaking one label into a checked row stops the train
    # stage before anything is fitted (the stage checks the probe rows; S7 compares every dev row)
    root = trained.copy(tmp_path)
    before = {d: digest_file(fraud_project.work(root) / "model" / d / "train.json") for d in MODELS}
    real = ft.history_aggregates
    probe = int(ft.probe_rows(inputs.n_train, inputs.n_dev)[-1])

    def leaking(hh: ft.History, rows: np.ndarray | None = None) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = real(hh, rows)
        hit = np.flatnonzero((np.arange(len(hh)) if rows is None else np.asarray(rows)) == probe)
        out["term_fraud_14d"] = out["term_fraud_14d"].copy()
        out["term_fraud_14d"][hit] += 1
        return out

    monkeypatch.setattr(ft, "history_aggregates", leaking)
    with pytest.raises(va.LeakageError):
        fraud_project.train(root, fraud_project.local_store(root))
    monkeypatch.undo()
    assert before == {d: digest_file(fraud_project.work(root) / "model" / d / "train.json") for d in MODELS}

    # a request carrying a label observed after its time is refused by the Predictor (a leak)
    _, (req,) = fraud_project.dev_requests(trained.root, np.array([chosen - inputs.n_train]))
    bad = copy.deepcopy(req)
    future = canonical_time(pd.Timestamp(req["tx_time"]) + pd.Timedelta(seconds=1))
    target = next(e for e in bad["terminal_history"] if e["label"] is None)
    target.update(label=1, label_observed_at=future)
    with pytest.raises(InvalidInput) as refused:
        trained.predictor("hgb").predict([bad])
    assert any(
        e["field"] == "terminal_history" and "future label" in e["error"] for e in refused.value.errors
    )
    # and label data that is older than its own transaction is refused before any feature exists
    broken = pd.DataFrame(
        [
            {
                "transaction_id": "r4",
                "label": 1,
                "observed_at": pd.Timestamp("2026-01-01T00:00:00Z"),
                "version": 1,
            }
        ]
    )
    with pytest.raises(ft.FeatureError):
        ft.prepare(_tiny_history()[0], broken)


# --------------------------------------------------------------------------- U02-S2


def test_unarrived_labels_are_never_negatives(trained: Trained, tmp_path: Path) -> None:
    known = Known.of(trained.root)
    train = known.train
    doc = trained.doc("hgb")
    fit = doc["fit"]
    cutoff = train["tx_time"].max()
    burn_end = known.tx["tx_time"].min() + fit["burn_in_days"] * DAY
    at_cut = [known.label_at(tid, cutoff) for tid in train["transaction_id"]]
    observed = np.array([lab is not None for lab, _ in at_cut])
    fit_mask = observed & (train["tx_time"] >= burn_end).to_numpy()
    assert fit["cutoff"] == cutoff.isoformat()
    assert fit["rows"] == int(fit_mask.sum()) < len(train)
    assert fit["rows_digest"] == digest_json(sorted(train.loc[fit_mask, "row_id"].astype(str)))
    y = np.array([lab for (lab, _), m in zip(at_cut, fit_mask, strict=True) if m])
    assert (fit["positives"], fit["negatives"]) == (int((y == 1).sum()), int((y == 0).sum()))
    # never-arriving labels (the generator's flag, a column the adapter never reads) and labels that
    # arrive after the cutoff are excluded and counted, not taken as negatives
    never = train["label_never_arrives"].to_numpy()
    assert fit["excluded_no_label_event"] == int(never.sum()) > 0
    after = (~never) & (train["label_available_at"] > cutoff).to_numpy()
    assert fit["excluded_label_after_cutoff"] == int(after.sum()) > 0
    man = json.loads((trained.paths.data / "manifests" / "fraud_demo-split.manifest.json").read_text())
    facts = json.loads(next(n for n in man["notes"] if n.startswith("facts "))[6:])
    assert (
        fit["excluded_no_label_event"] + fit["excluded_label_after_cutoff"]
        == facts["train_labels_unavailable_at_train_end"]
    )
    corrected = sum(
        known.final_label(tid) != lab
        for tid, (lab, _), m in zip(train["transaction_id"], at_cut, fit_mask, strict=True)
        if m
    )
    assert fit["labels_corrected_after_cutoff"] == corrected  # the target is the version known at the cutoff
    run = trained.store.get_run(doc["mlflow_run_id"])
    assert run.params["fit_rows"] == str(fit["rows"]) and run.params["fit_rows_digest"] == fit["rows_digest"]
    assert run.params["excluded_no_label_event"] == str(int(never.sum()))

    # dev: rows without an observed label are not evaluated (unknown), never counted as negatives
    matured = _matured(known, known.dev)
    for model_dir in MODELS:
        d = trained.doc(model_dir)
        m = d["dev_metrics"]["average_precision"]
        assert (m["n"], m["n_positive"]) == (int((matured >= 0).sum()), int((matured == 1).sum()))
        assert d["dev_labels"]["unlabelled"] == int((matured < 0).sum()) > 0

    # behaviour: unarrived train labels arriving later as negatives change no model; arriving
    # before the cutoff (so that they *are* targets) changes them, so the check is not vacuous
    unarrived = train.loc[~observed, "transaction_id"].tolist()

    def arrive(at: pd.Timestamp | None) -> fraud_project.Transform:
        def apply(tx: pd.DataFrame, labels: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
            keep = labels[~labels["transaction_id"].isin(unarrived)]
            times = tx.set_index("transaction_id").loc[unarrived, "tx_time"]
            # after every train row's time (40 days later), or exactly at the cutoff (a target then)
            when = times + 40 * DAY if at is None else pd.Series(at, index=times.index)
            new = pd.DataFrame(
                {"transaction_id": unarrived, "label": 0, "observed_at": when.to_numpy(), "version": 1}
            )
            out = pd.concat([keep, new], ignore_index=True)
            return fraud_project._sync_label_meta(tx, out), out

        return apply

    reference = {d: trained.doc(d)["artifacts"][models.MODEL_FILES[MODELS[d]][0]] for d in ("logreg", "hgb")}

    def fitted(transform: fraud_project.Transform, name: str) -> tuple[dict[str, str], dict[str, Any]]:
        root = fraud_project.make_project(tmp_path, transform=transform, name=name)
        fraud_project.stage_inputs(root)
        prep = fp.prepare(root, fraud_project.work(root), fit["burn_in_days"])
        tp = fraud_project.params(root)["train"]
        out = {}
        for d in ("logreg", "hgb"):
            mid = MODELS[d]
            m = models.fit(mid, prep.x[prep.fit_idx], prep.y_fit, seed=0, params=tp[d])
            out[d] = digest_bytes(models.to_bytes(mid, m))
        return out, prep.fit

    late, late_fit = fitted(arrive(None), "late")
    assert late == reference and late_fit["rows_digest"] == fit["rows_digest"]
    early, early_fit = fitted(arrive(cutoff), "early")
    assert early_fit["rows"] > fit["rows"] and all(early[d] != reference[d] for d in reference)

    # the Predictor keeps unknown apart from negative: the same history with nulls turned into 0
    # labels has more known labels and a lower observed fraud rate
    _, reqs = fraud_project.dev_requests(trained.root)

    def recent(r: dict[str, Any]) -> list[Any]:  # canonical time strings sort like the times
        start = canonical_time(pd.Timestamp(r["tx_time"]) - 14 * DAY)
        return [e["label"] for e in r["terminal_history"] if e["tx_time"] >= start]

    req = next(r for r in reqs if 1 in recent(r) and None in recent(r))
    as_negative = copy.deepcopy(req)
    for e in as_negative["terminal_history"]:
        if e["label"] is None:
            e.update(label=0, label_observed_at=e["tx_time"])
    x_unknown, x_negative = features_of_records([req]), features_of_records([as_negative])
    j = ft.FEATURE_NAMES.index("term_fraud_rate_14d")
    assert x_unknown[0, j] > x_negative[0, j]


# --------------------------------------------------------------------------- U02-S3


def test_label_delay_and_terminal_compromise_are_replayed(trained: Trained, tmp_path: Path) -> None:
    known = Known.of(trained.root)
    # the generator's 7-day delay: an entry's label is known exactly when it was disclosed by then
    ids, reqs = fraud_project.dev_requests(trained.root, np.arange(0, len(known.dev), 25))
    seen = 0
    for rid, req in zip(ids, reqs, strict=True):
        t = pd.Timestamp(req["tx_time"])
        for key, side in (("customer_id", "customer_history"), ("terminal_id", "terminal_history")):
            row = known.tx.loc[known.tx["row_id"] == rid].iloc[0]
            for want, got in zip(known.history(row, key), req[side], strict=True):
                assert got == want
                if got["label"] is not None:
                    seen += 1
                    assert pd.Timestamp(got["label_observed_at"]) <= t
                    assert pd.Timestamp(got["tx_time"]) + 7 * DAY <= t
    assert seen > 0
    # training under the default delay: the excluded labels are exactly the last 7 days before the cutoff
    fit = trained.doc("logreg")["fit"]
    cutoff = known.train["tx_time"].max()
    late = known.train[(~known.train["label_never_arrives"]) & (known.train["label_available_at"] > cutoff)]
    assert fit["excluded_label_after_cutoff"] == len(late) and (late["tx_time"] > cutoff - 7 * DAY).all()

    # a 10-day delay: more train labels are unknown at the cutoff, and no history label is younger
    root10 = fraud_project.make_project(
        tmp_path, transform=fraud_project.with_label_delay(10), name="delay10"
    )
    fraud_project.stage_inputs(root10)
    prep10 = fp.prepare(root10, fraud_project.work(root10), fit["burn_in_days"])
    k10 = Known.of(root10)
    late10 = k10.train[(~k10.train["label_never_arrives"]) & (k10.train["label_available_at"] > cutoff)]
    assert prep10.fit["excluded_label_after_cutoff"] == len(late10) > len(late)
    assert (late10["tx_time"] > cutoff - 10 * DAY).all()
    _, reqs10 = fraud_project.dev_requests(root10, np.arange(0, len(k10.dev), 40))
    for req in reqs10:
        t = pd.Timestamp(req["tx_time"])
        for e in req["customer_history"] + req["terminal_history"]:
            assert (e["label"] is not None) <= (pd.Timestamp(e["tx_time"]) + 10 * DAY <= t)

    # terminal compromise across the train/dev boundary: every transaction of the busiest terminal
    # for 14 days is fraud; its labels show up in the terminal features 7 days later, not before
    terminal = known.tx["terminal_id"].value_counts().index[0]
    dev_start = known.dev["tx_time"].min().floor("D")
    start = dev_start - 3 * DAY
    root_tc = fraud_project.make_project(
        tmp_path, transform=fraud_project.with_terminal_compromise(terminal, start), name="compromise"
    )
    fraud_project.stage_inputs(root_tc)
    store = fraud_project.local_store(root_tc)
    docs = fraud_project.train(root_tc, store)
    ktc = Known.of(root_tc)
    hit = (
        (ktc.tx["terminal_id"] == terminal)
        & (ktc.tx["tx_time"] >= start)
        & (ktc.tx["tx_time"] < start + 14 * DAY)
    )
    assert int(ktc.tx.loc[hit, "is_fraud"].sum()) == int(hit.sum()) > 20
    inputs = fraud_project.history(root_tc)
    x, agg = ft.features_of(inputs.history)
    dev_pos = inputs.dev_idx
    at_t = dev_pos[(inputs.history.terminal[dev_pos] == terminal)]
    for pos in at_t:
        row = ktc.tx.iloc[pos]
        want = _expected_aggregates(ktc.history(row, "terminal_id"), row["tx_time"], "term")
        assert int(agg["term_fraud_14d"][pos]) == want["term_fraud_14d"]
    t_at = ktc.tx.iloc[at_t]["tx_time"]
    early = at_t[(t_at < start + 7 * DAY).to_numpy()]
    later = at_t[((t_at >= start + 8 * DAY) & (t_at < start + 14 * DAY)).to_numpy()]
    assert early.size and later.size
    j = ft.FEATURE_NAMES.index("term_fraud_rate_14d")
    rate = {"early": float(x[early, j].mean()), "later": float(x[later, j].mean())}
    assert rate["later"] > rate["early"] + 0.2, rate
    # dev metrics follow their definitions on the replay: recomputed from the dev prediction files and
    # the matured labels (the compromise's dev frauds included)
    matured = _matured(ktc, ktc.dev)
    assert int(((matured == 1) & (ktc.dev["fraud_scenario"] == "terminal_compromise").to_numpy()).sum()) > 0
    days = _dev_days(ktc.dev)
    for model_dir in MODELS:
        doc = docs[model_dir]
        pred = pd.read_parquet(fraud_project.work(root_tc) / "predictions" / model_dir / "dev.parquet")
        assert pred["row_id"].tolist() == ktc.dev["row_id"].tolist()
        s = pred["score"].to_numpy()
        k = matured >= 0
        m = doc["dev_metrics"]
        assert m["average_precision"]["value"] == pytest.approx(lib.average_precision(matured[k], s[k]))
        cap = doc["threshold"]["daily_review_cap"]
        codes = np.unique(days[k], return_inverse=True)[1]
        want_rc = lib.recall_at_daily_review_cap(np.column_stack([matured[k], codes]), s[k], review_cap=cap)
        assert m["recall_at_daily_review_cap"]["value"] == pytest.approx(want_rc)
        assert m["average_precision"]["n_positive"] == int((matured == 1).sum())


def test_rare_class_and_selective_review_bias_are_reported(trained: Trained, tmp_path: Path) -> None:
    known = Known.of(trained.root)
    dev_start, dev_end = known.dev["tx_time"].min().floor("D"), known.dev["tx_time"].max().floor("D") + DAY
    # an extremely rare dev class: 3 positive labels -> inconclusive, never 0
    root = fraud_project.make_project(
        tmp_path, transform=fraud_project.with_rare_dev_positives(dev_start, dev_end, 3), name="rare"
    )
    fraud_project.stage_inputs(root)
    store = fraud_project.local_store(root)
    docs = fraud_project.train(root, store)
    kr = Known.of(root)
    assert int((_matured(kr, kr.dev) == 1).sum()) == 3
    for model_dir, doc in docs.items():
        for name, m in doc["dev_metrics"].items():
            assert m["status"] == "inconclusive" and m["value"] is None, (model_dir, name)
            assert "rare class: 3 positives < min_samples.positives 50" in m["reason"]
        run = store.get_run(doc["mlflow_run_id"])
        assert (
            "dev.average_precision" not in run.metrics and "dev.recall_at_daily_review_cap" not in run.metrics
        )
        assert run.tags["dev.average_precision.status"] == "inconclusive"
        assert run.metrics["dev.max_daily_reviews"] <= doc["threshold"]["daily_review_cap"]  # needs no labels
    comparison = json.loads((fraud_project.work(root) / "model" / "comparison.json").read_text())
    assert all(v["minus_baseline"]["average_precision"] is None for v in comparison["models"].values())
    # a single class and no rows are inconclusive as well (the metric library, not 0)
    for y in (np.zeros(80, int), np.ones(80, int), np.zeros(0, int)):
        out = dev_metrics(
            y, np.linspace(0, 1, y.size), np.zeros(y.size, int), threshold=0.5, review_cap=3,
            missed_fraud_cost=20.0, reviews=0, n_days=1, min_positives=50, min_negatives=50,
        )  # fmt: skip
        assert all(m.status == "inconclusive" and m.value is None and m.reason for m in out.values())

    # selective review: only the largest 30% of amounts were reviewed, so only they have labels
    root = fraud_project.make_project(
        tmp_path, transform=fraud_project.with_selective_review(0.3), name="selective"
    )
    fraud_project.stage_inputs(root)
    store = fraud_project.local_store(root)
    docs = fraud_project.train(root, store)
    ks = Known.of(root)
    cutoff = ks.train["tx_time"].max()
    burn_end = ks.tx["tx_time"].min() + docs["hgb"]["fit"]["burn_in_days"] * DAY
    labelled_train = np.array([ks.label_at(t, cutoff)[0] for t in ks.train["transaction_id"]], dtype=object)
    fit_mask = (
        np.array([v is not None for v in labelled_train]) & (ks.train["tx_time"] >= burn_end).to_numpy()
    )
    reviewed = (ks.train["amount"] >= np.quantile(ks.tx["amount"], 0.7)).to_numpy()
    assert not (fit_mask & ~reviewed).any()  # no unreviewed row is a target
    matured = _matured(ks, ks.dev)
    for doc in docs.values():
        fit = doc["fit"]
        assert fit["rows"] == int(fit_mask.sum())
        assert fit["negatives"] == sum(labelled_train[fit_mask] == 0)  # reviewed negatives only
        report = doc["label_report"]
        assert report["selective_review_suspected"] is True
        cov = report["dev_eventual"]
        assert cov["high_amount"]["coverage"] > 0.9 > 0.5 > cov["other_amount"]["coverage"]
        assert report["max_coverage_gap"] > fp.SELECTIVE_GAP
        m = doc["dev_metrics"]["average_precision"]
        assert (m["n"], m["n_negative"]) == (int((matured >= 0).sum()), int((matured == 0).sum()))
        assert doc["dev_labels"]["unlabelled"] == int((matured < 0).sum()) > len(ks.dev) // 2
        run = store.get_run(doc["mlflow_run_id"])
        assert run.tags["label.selective_review_suspected"] == "true"
        assert run.metrics["dev.unlabelled_rows"] == float(doc["dev_labels"]["unlabelled"])
    # the shared project's labels are not selective
    base = trained.doc("hgb")["label_report"]
    assert base["selective_review_suspected"] is False and base["max_coverage_gap"] < fp.SELECTIVE_GAP
    assert (
        trained.store.get_run(trained.doc("hgb")["mlflow_run_id"]).tags["label.selective_review_suspected"]
        == "false"
    )


# --------------------------------------------------------------------------- U02-S4


def test_daily_review_cap_threshold_is_chosen_on_dev_and_frozen(trained: Trained) -> None:
    params = yaml.safe_load((trained.root / "pipelines" / CASE / "params.yaml").read_text())
    tp = params["train"]
    assert tp["review_share"] == 0.02 and tp["review_cap_status"] == "proposal_pending_business_owner"
    known = Known.of(trained.root)
    days = _dev_days(known.dev)
    cap = max(1, math.ceil(0.02 * float(np.median(pd.Series(days).value_counts()))))
    matured = _matured(known, known.dev)
    k = matured >= 0
    codes = np.unique(days[k], return_inverse=True)[1]
    ids, reqs = fraud_project.dev_requests(trained.root, np.arange(0, len(known.dev), 9))
    by_id = {rid: i for i, rid in enumerate(known.dev["row_id"])}
    evaluation = load_document(
        trained.root / "contracts" / "cases" / CASE / "evaluation.yaml", expect=EvaluationContract
    )
    assert isinstance(evaluation, EvaluationContract)
    for model_dir, digest in trained.frozen.items():
        man = load_candidate(trained.paths, digest)
        cfg = man.inference_config
        t = cfg["threshold"]
        assert (
            isinstance(t, float)
            and cfg["daily_review_cap"] == cap
            and isinstance(cfg["daily_review_cap"], int)
        )
        assert cfg["score_direction"] == FRAUD_SCORE_DIRECTION and cfg["policy"] == "score_gte_threshold"
        assert cfg["review_cap_status"] == "proposal_pending_business_owner"
        assert cfg["threshold_status"] == "derived_on_dev_from_the_proposed_review_cap"
        # recomputed from the dev prediction file: no dev day above the cap, and the threshold is the
        # lowest such dev score
        s = trained.dev_predictions(model_dir)["score"].to_numpy()
        assert _per_day_reviews(s, days, t) <= cap
        below = s[s < t]
        if below.size:
            assert _per_day_reviews(s, days, float(below.max())) > cap
        assert cfg["dev_max_daily_reviews"] == _per_day_reviews(s, days, t)
        bundle = object_dir(trained.paths.objects, bundle_object_digest(man))
        frozen = json.loads((bundle / "artifacts" / "config" / "threshold.json").read_text())
        assert (frozen["threshold"], frozen["daily_review_cap"]) == (t, cap)
        out = trained.predictor(model_dir).predict(reqs)
        assert {o["threshold"] for o in out} == {t} and {o["policy"] for o in out} == {"score_gte_threshold"}
        assert [o["review_recommended"] for o in out] == [bool(s[by_id[r]] >= t) for r in ids]
        # dev metrics recomputed from the file and the matured labels equal the recorded ones
        doc = trained.doc(model_dir)
        run = trained.store.get_run(doc["mlflow_run_id"])
        ap = lib.average_precision(matured[k], s[k])
        rc = lib.recall_at_daily_review_cap(np.column_stack([matured[k], codes]), s[k], review_cap=cap)
        assert doc["dev_metrics"]["average_precision"]["value"] == pytest.approx(ap)
        assert doc["dev_metrics"]["recall_at_daily_review_cap"]["value"] == pytest.approx(rc)
        assert run.metrics["dev.average_precision"] == pytest.approx(ap)
        assert run.metrics["dev.recall_at_daily_review_cap"] == pytest.approx(rc)
        assert run.metrics["dev.daily_review_cap"] == cap and run.metrics["dev.threshold"] == t
        # the trusted-side dev inputs of `factory eval propose-thresholds` carry the same frozen cut
        d = dev_inputs(trained.root, model_dir, evaluation)
        assert (d.threshold, d.daily_review_cap) == (t, cap) and d.unlabelled_rows == int((~k).sum())
        assert d.metric_params == {"recall_at_daily_review_cap": {"review_cap": float(cap)}}
        assert d.row_ids.tolist() == known.dev.loc[k, "row_id"].tolist()
        assert np.array_equal(d.y_true, matured[k]) and np.array_equal(d.scores, s[k])
        assert d.clusters.tolist() == known.dev.loc[k, "customer_id"].tolist()
        assert set(d.slices) == {sl.name for sl in evaluation.slices}
    d = dev_inputs(trained.root, "baseline", evaluation)  # the CLI default: the baseline's dev predictions
    proposal = propose_thresholds(
        evaluation,
        d.y_true,
        d.scores,
        split="dev",
        source=d.source,
        row_ids=d.row_ids,
        dev_row_ids=dev_row_ids_from_assignment(trained.paths.data / "splits" / CASE / "assignment.parquet"),
        paths=trained.paths,
        slices=d.slices,
        clusters=d.clusters,
        days=d.days,
        metric_params=d.metric_params,
    )
    assert proposal.to_document()["status"] == "draft"  # a draft for the evaluation owner, nothing decided
    # the baseline and both comparisons side by side (dev exploration)
    comparison = json.loads((fraud_project.work(trained.root) / "model" / "comparison.json").read_text())
    assert comparison["baseline"] == "baseline" and set(comparison["models"]) == set(MODELS)
    base_ap = comparison["models"]["baseline"]["metrics"]["average_precision"]["value"]
    for model_dir, row in comparison["models"].items():
        ap_value = row["metrics"]["average_precision"]["value"]
        assert row["minus_baseline"]["average_precision"] == pytest.approx(ap_value - base_ap)
        assert row["model_id"] == MODELS[model_dir]

    # selection property on random and tied scores: never above the cap on any day, never needlessly high
    rng = np.random.default_rng(5)
    for _ in range(200):
        n = int(rng.integers(1, 300))
        sc = (
            rng.integers(0, int(rng.integers(1, 30)), n).astype(float)
            if rng.random() < 0.5
            else rng.normal(size=n)
        )
        dd = rng.integers(0, int(rng.integers(1, 8)), n)
        c = int(rng.integers(1, 12))
        thr = th.select_threshold(sc, dd, c)
        assert _per_day_reviews(sc, dd, thr) <= c
        lower = sc[sc < thr]
        if lower.size:
            assert _per_day_reviews(sc, dd, float(lower.max())) > c
    assert (
        th.select_threshold(np.array([5.0, 5.0, 5.0, 1.0]), np.zeros(4, int), 2) > 5.0
    )  # ties are not split


def test_loss_assumption_is_recorded_as_a_pending_proposal(trained: Trained, tmp_path: Path) -> None:
    business = load_document(ROOT / "contracts" / "cases" / CASE / "business.yaml", expect=BusinessContract)
    assert isinstance(business, BusinessContract)
    cost = next(a for a in business.loss_assumptions if a.name == "missed_fraud_cost")
    assert isinstance(cost.value, Unknown)  # the business owner has not decided; the adapter did not either
    text = (trained.root / "pipelines" / CASE / "params.yaml").read_text()
    tp = yaml.safe_load(text)["train"]
    assert (
        tp["missed_fraud_cost"] == 20.0
        and tp["missed_fraud_cost_status"] == "synthetic_assumption_pending_business_owner"
    )
    assert "proposals of the U02 adapter, not decisions" in text
    known = Known.of(trained.root)
    matured = _matured(known, known.dev)
    days = _dev_days(known.dev)
    for model_dir, digest in trained.frozen.items():
        doc = trained.doc(model_dir)
        assert doc["loss_assumption"] == {
            "missed_fraud_cost": 20.0,
            "status": "synthetic_assumption_pending_business_owner",
            "business_contract": "unknown",
            "unit": "relative to one review",
        }
        run = trained.store.get_run(doc["mlflow_run_id"])
        assert (
            run.params["missed_fraud_cost"] == "20.0" and run.params["loss_assumption_contract"] == "unknown"
        )
        assert run.params["missed_fraud_cost_status"] == "synthetic_assumption_pending_business_owner"
        assert run.tags["loss_assumption.status"] == "synthetic_assumption_pending_business_owner"
        cfg = load_candidate(trained.paths, digest).inference_config
        assert cfg["missed_fraud_cost"] == 20.0
        assert cfg["missed_fraud_cost_status"] == "synthetic_assumption_pending_business_owner"
        # the assumed loss follows its definition: (reviews + cost x missed labelled frauds) / days
        s = trained.dev_predictions(model_dir)["score"].to_numpy()
        t = cfg["threshold"]
        missed = int(((matured == 1) & (s < t)).sum())
        want = (int((s >= t).sum()) + 20.0 * missed) / len(np.unique(days))
        assert doc["dev_metrics"]["assumed_loss_per_day"]["value"] == pytest.approx(want)

    # another assumed cost changes the reported loss and the trial, never the threshold or the cap
    root = trained.copy(tmp_path)
    store = fraud_project.local_store(root)
    other = fraud_project.train(root, store, overrides={"missed_fraud_cost": 50.0})
    for model_dir in MODELS:
        before, after = trained.doc(model_dir), other[model_dir]
        assert after["trial_key"] != before["trial_key"] and after["mlflow_run_id"] != before["mlflow_run_id"]
        assert after["threshold"]["threshold"] == before["threshold"]["threshold"]
        assert after["threshold"]["daily_review_cap"] == before["threshold"]["daily_review_cap"]
        s = pd.read_parquet(fraud_project.work(root) / "predictions" / model_dir / "dev.parquet")[
            "score"
        ].to_numpy()
        t = after["threshold"]["threshold"]
        missed = int(((matured == 1) & (s < t)).sum())
        assert after["dev_metrics"]["assumed_loss_per_day"]["value"] == pytest.approx(
            (int((s >= t).sum()) + 50.0 * missed) / len(np.unique(days))
        )
    # once the business owner decides a value, a different value in params is refused
    bfile = root / "contracts" / "cases" / CASE / "business.yaml"
    data = yaml.safe_load(bfile.read_text())
    data["loss_assumptions"][0]["value"] = 10.0
    bfile.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
    with pytest.raises(fp.TrainError, match=r"decided in business\.yaml"):
        fp.train(root, fraud_project.work(root), fraud_project.params(root), tracking=store)


# --------------------------------------------------------------------------- U02-S5


@pytest.mark.slow
@pytest.mark.timeout(900)
def test_pipeline_trains_baseline_and_comparisons_with_mlflow_evidence(tmp_path: Path) -> None:
    root = fraud_project.make_project(tmp_path)
    spec_deps = stage_deps(root, CASE)
    package = {str(p.relative_to(ROOT)) for p in (ROOT / PKG).glob("*.py")}
    for name in ("train", "predict_dev"):
        assert set(STAGE_DEPS[name]) <= set(spec_deps[name]["deps"])
    # every adapter module the stages import is a train dependency; freeze, serving and the trusted
    # evaluation inputs are not part of the DAG
    assert package - set(spec_deps["train"]["deps"]) == {
        f"{PKG}/{m}.py" for m in ("candidate", "predictor", "evaldata")
    }
    assert ".factory/work/fraud_demo/split.json" in spec_deps["train"]["deps"]  # the label events

    rec = run(root, CASE)
    assert rec["exit_code"] == 0, rec["stderr_tail"]
    assert rec["ran"] == ["validate", "split", "features", "train", "predict_dev"]
    paths = FactoryPaths(root)
    work = paths.work / CASE
    store = fraud_project.local_store(root)
    dev = pd.read_parquet(paths.data / "splits" / CASE / "dev.parquet")
    runs = {}
    for model_dir, model_id in MODELS.items():
        doc = json.loads((work / "model" / model_dir / "train.json").read_text())
        found = store.find_runs(TAG_TRIAL, doc["trial_key"])
        assert [r.run_id for r in found] == [doc["mlflow_run_id"]]
        r = runs[model_dir] = found[0]
        assert r.status == "FINISHED" and r.experiment == "fraud_demo"
        assert r.tags[TAG_BASELINE] == ("true" if model_dir == "baseline" else "false")
        assert r.params["model_id"] == model_id and r.params["family"] == models.FAMILIES[model_id]
        assert r.params["fit_rows"] == str(doc["fit"]["rows"]) and r.params["review_share"] == "0.02"
        for name in ("average_precision", "recall_at_daily_review_cap"):
            assert 0.0 <= r.metrics[f"dev.{name}"] <= 1.0 and r.tags[f"dev.{name}.status"] == "ok"
        assert r.metrics["dev.threshold"] == doc["threshold"]["threshold"]
        assert r.metrics["resource.wall_seconds"] >= 0
        for split in ("train", "dev"):
            assert r.tags[f"factory.dataset.fraud-features.{split}"] == digest_file(
                work / "features" / f"{split}.parquet"
            )
            assert r.tags[f"factory.dataset.fraud-label-events.{split}"] == digest_file(
                work / "split" / f"{split}_label_events.parquet"
            )
        art = Path(store.client.get_run(r.run_id).info.artifact_uri.removeprefix("file://")) / "model"
        for name, digest in doc["artifacts"].items():
            assert r.params[f"artifact.{name}"] == digest == digest_file(art / name)
            assert digest_file(work / "model" / model_dir / name) == digest
        assert (art / "signature.json").is_file()
        pred = pd.read_parquet(work / "predictions" / model_dir / "dev.parquet")
        assert list(pred.columns) == ["row_id", "score"]
        assert pred["row_id"].tolist() == dev["row_id"].astype(str).tolist()
        assert pred["score"].dtype == np.float64 and np.isfinite(pred["score"]).all()
    assert len({r.run_id for r in runs.values()}) == 3

    again = run(root, CASE)
    assert again["exit_code"] == 0 and again["ran"] == [], again
    for model_dir, r in runs.items():
        doc = json.loads((work / "model" / model_dir / "train.json").read_text())
        assert [x.run_id for x in store.find_runs(TAG_TRIAL, doc["trial_key"])] == [r.run_id]


# --------------------------------------------------------------------------- U02-S6


def test_frozen_candidate_loads_with_the_interface_schemas(trained: Trained, tmp_path: Path) -> None:
    _, reqs = fraud_project.dev_requests(trained.root, np.arange(0, 60, 3))
    fields = output_fields(CASE)
    py_type = {"float": float, "bool": bool, "str": str}
    for model_dir, digest in trained.frozen.items():
        model_id = MODELS[model_dir]
        check = verify_candidate(trained.paths, digest, data=True)
        assert check.ok, check.problems
        man = load_candidate(trained.paths, digest)
        bundle = object_dir(trained.paths.objects, bundle_object_digest(man))
        # the bundle's schemas are exactly the fixed interface documents
        assert (bundle / "schema" / "input.json").read_bytes() == canonical_bytes(input_schema(CASE))
        assert (bundle / "schema" / "output.json").read_bytes() == canonical_bytes(output_schema(CASE))
        assert man.input_schema == digest_json(input_schema(CASE))
        assert man.output_schema == digest_json(output_schema(CASE))
        art = {a.path: a for a in man.artifacts}
        file, loader = models.MODEL_FILES[model_id]
        assert art[f"model/{file}"].loader == loader
        assert art[f"model/{file}"].trusted_types == list(models.TRUSTED_TYPES[model_id])
        mv = trained.store.get_model_version(f"fraud_demo-{model_id}", int(man.run.mlflow_model_version or 0))
        assert mv.run_id == man.run.mlflow_run_id == trained.doc(model_dir)["mlflow_run_id"]

        pred = resolve_loader(CASE)(bundle, man)  # the loader serving and batch use
        assert isinstance(pred, Predictor)
        info = pred.info
        assert info.case == CASE and info.candidate == digest and info.model_id == model_id
        assert info.model_version == mv.version and info.max_batch == 256
        assert (info.input_schema, info.output_schema) == (man.input_schema, man.output_schema)
        pred.warmup()
        out = pred.predict(reqs)
        assert len(out) == len(reqs)
        for o in out:
            assert list(o) == list(fields)  # exactly the declared fields, in order
            assert all(type(o[k]) is py_type[dt] for k, dt in fields.items())
            assert o["review_recommended"] is (o["fraud_score"] >= o["threshold"])
        json.dumps(out, allow_nan=False)
        assert pred.predict(reqs) == out  # deterministic
        before = copy.deepcopy(reqs)
        normalized = pred.validate(reqs)
        assert reqs == before and normalized == reqs  # the builder already writes canonical values

        from mlops_factory.serving.loader import load_predictor

        served = load_predictor(trained.paths, digest)
        assert served.warmed and served.manifest == man and served.predictor.info == info
        assert served.predictor.predict(reqs) == out

        broken = tmp_path / f"bundle-{model_dir}"
        shutil.copytree(bundle, broken)
        target = broken / "artifacts" / "model" / file
        target.chmod(0o644)
        data = bytearray(target.read_bytes())
        data[len(data) // 2] ^= 0x01
        target.write_bytes(bytes(data))
        with pytest.raises(PredictorLoadError):
            resolve_loader(CASE)(broken, man)
        other = CandidateManifest.model_validate({**man.model_dump(), "case": "anomaly_demo"})
        with pytest.raises(PredictorLoadError):
            resolve_loader(CASE)(bundle, other)
        moved = CandidateManifest.model_validate(
            {**man.model_dump(), "inference_config": {**man.inference_config, "threshold": 0.5}}
        )
        with pytest.raises(PredictorLoadError):  # not the frozen candidate (candidate.json digest)
            resolve_loader(CASE)(bundle, moved)


def _entry(when: str, amount: float = 10.0, label: Any = None, seen: str | None = None) -> dict[str, Any]:
    return {"tx_time": when, "amount": amount, "label": label, "label_observed_at": seen}


def test_invalid_requests_are_rejected(trained: Trained) -> None:
    _, reqs = fraud_project.dev_requests(trained.root, np.arange(40, 400, 30))
    good = next(
        r
        for r in reqs
        if any(e["label"] is not None for e in r["terminal_history"]) and r["customer_history"]
    )
    t = pd.Timestamp(good["tx_time"])
    ts = canonical_time
    ok_entry = good["terminal_history"][0]

    def with_entry(side: str, entry: Any, at: int | None = None) -> dict[str, Any]:
        rec: dict[str, Any] = copy.deepcopy(good)
        entries = rec[side]
        entries.insert(len(entries) if at is None else at, entry)
        return rec

    cases: list[tuple[dict[str, Any], str, str]] = [
        ({**good, "is_fraud": 0}, "is_fraud", "unexpected field"),
        ({**good, "fraud_scenario": "none"}, "fraud_scenario", "unexpected field"),
        ({**good, "row_id": "x"}, "row_id", "unexpected field"),
        ({k: v for k, v in good.items() if k != "terminal_history"}, "terminal_history", "missing field"),
        ({**good, "amount": float("nan")}, "amount", "finite number"),
        ({**good, "amount": float("inf")}, "amount", "finite number"),
        ({**good, "amount": -0.01}, "amount", ">= 0"),
        ({**good, "amount": True}, "amount", "finite number"),
        ({**good, "amount": "12.5"}, "amount", "finite number"),
        ({**good, "amount": None}, "amount", "missing value"),
        ({**good, "tx_time": "2026-02-10 12:00:00"}, "tx_time", "UTC time string"),
        ({**good, "tx_time": "2026-02-10T12:00:00+00:00"}, "tx_time", "UTC time string"),
        ({**good, "tx_time": "2026-02-30T12:00:00Z"}, "tx_time", "UTC time string"),
        ({**good, "tx_time": 1767225600}, "tx_time", "UTC time string"),
        ({**good, "customer_id": "c" * 65}, "customer_id", "1..64 characters"),
        ({**good, "customer_id": ""}, "customer_id", "1..64 characters"),
        ({**good, "terminal_id": 7}, "terminal_id", "1..64 characters"),
        ({**good, "customer_history": "[]"}, "customer_history", "must be a list"),
        ({**good, "customer_history": None}, "customer_history", "missing value"),
        (
            {**good, "terminal_history": [ok_entry] * (FRAUD_MAX_HISTORY + 1)},
            "terminal_history",
            f"more than {FRAUD_MAX_HISTORY}",
        ),
        # history at or after the request time, or older than the window (rule H1)
        (with_entry("customer_history", _entry(ts(t))), "customer_history", "rule H1"),
        (
            with_entry("customer_history", _entry(ts(t + pd.Timedelta(minutes=5)))),
            "customer_history",
            "rule H1",
        ),
        (
            with_entry("terminal_history", _entry(ts(t - WINDOW - pd.Timedelta(seconds=1))), 0),
            "terminal_history",
            "rule H1",
        ),
        (
            with_entry("terminal_history", _entry("2026-01-05"), 0),
            "terminal_history",
            "tx_time must be a UTC time string",
        ),
        # labels (rule H2)
        (
            with_entry("customer_history", _entry(ts(t - DAY), label=1, seen=ts(t + DAY))),
            "customer_history",
            "future label",
        ),
        (with_entry("customer_history", _entry(ts(t - DAY), label=0)), "customer_history", "both be null"),
        (
            with_entry("customer_history", _entry(ts(t - DAY), seen=ts(t - DAY))),
            "customer_history",
            "both be null",
        ),
        (
            with_entry("customer_history", _entry(ts(t - DAY), label=1, seen=ts(t - 2 * DAY))),
            "customer_history",
            "before its own transaction",
        ),
        (
            with_entry("customer_history", _entry(ts(t - DAY), label=2, seen=ts(t - DAY))),
            "customer_history",
            "label must be null, 0 or 1",
        ),
        (
            with_entry("customer_history", _entry(ts(t - DAY), label=True, seen=ts(t - DAY))),
            "customer_history",
            "label must be null, 0 or 1",
        ),
        (
            with_entry("customer_history", _entry(ts(t - DAY), label=1.0, seen=ts(t - DAY))),
            "customer_history",
            "label must be null, 0 or 1",
        ),
        # entry values and fields
        (
            with_entry("customer_history", _entry(ts(t - DAY), amount=float("nan"))),
            "customer_history",
            "finite number",
        ),
        (with_entry("customer_history", _entry(ts(t - DAY), amount=-5.0)), "customer_history", ">= 0"),
        (
            with_entry("customer_history", {**_entry(ts(t - DAY)), "customer_id": "c1"}),
            "customer_history",
            "unexpected field",
        ),
        (
            with_entry("customer_history", {"tx_time": ts(t - DAY), "amount": 1.0}),
            "customer_history",
            "missing field",
        ),
        (with_entry("customer_history", "entry"), "customer_history", "must be an object"),
        # not ascending (rule H3)
        (
            with_entry("terminal_history", _entry(ts(t - pd.Timedelta(seconds=1))), 0),
            "terminal_history",
            "rule H3",
        ),
    ]
    pred = trained.predictor("hgb")
    for rec, fld, error in cases:
        before = copy.deepcopy(rec)
        with pytest.raises(InvalidInput) as info:
            pred.predict([good, rec])
        errs = info.value.errors
        assert any(e["index"] == 1 and e["field"] == fld and error in e["error"] for e in errs), (
            fld,
            error,
            errs,
        )
        assert all(e["index"] == 1 for e in errs), errs  # the valid record is not blamed
        assert rec == before  # input not mutated
        assert all(str(v) not in " ".join(e["error"] for e in errs) for v in ("c" * 65, "12.5"))
    with pytest.raises(InvalidInput):
        pred.predict([good] * (pred.info.max_batch + 1))
    with pytest.raises(InvalidInput):
        pred.validate(good)  # type: ignore[arg-type]  # one record, not a list
    with pytest.raises(InvalidInput):
        pred.validate(["not a record"])  # type: ignore[list-item]
    assert pred.predict([]) == []
    # integers are numbers; a history may be empty; a label known exactly at the request time is valid
    as_int = {**good, "amount": int(good["amount"]) + 1}
    assert pred.validate([as_int])[0]["amount"] == float(as_int["amount"])
    empty = {**good, "customer_history": [], "terminal_history": []}
    edge = with_entry("customer_history", _entry(ts(t - WINDOW), label=1, seen=ts(t)), 0)
    assert len(pred.predict([empty, edge])) == 2


# --------------------------------------------------------------------------- U02-S7


def test_predictor_on_built_requests_matches_dev_predictions(trained: Trained) -> None:
    known = Known.of(trained.root)
    ids, reqs = fraud_project.dev_requests(trained.root)
    assert ids == known.dev["row_id"].tolist()
    # the requests follow rules H1–H3 (checked against the test's own view of the data)
    for i in range(0, len(reqs), 50):
        row = known.dev.iloc[i]
        assert reqs[i]["customer_history"] == known.history(row, "customer_id")
        assert reqs[i]["terminal_history"] == known.history(row, "terminal_id")
        want = {
            "customer_id": row["customer_id"],
            "terminal_id": row["terminal_id"],
            "amount": float(row["amount"]),
        }
        assert {k: reqs[i][k] for k in want} == want
        assert set(reqs[i]) == {f["name"] for f in input_schema(CASE)["fields"]}
    # the features the Predictor computes from the requests are the pipeline's (vectorized) features
    inputs = fraud_project.history(trained.root)
    x_pipeline, _ = ft.features_of(inputs.history, inputs.dev_idx)
    x_requests = np.vstack([features_of_records(reqs[i : i + 256]) for i in range(0, len(reqs), 256)])
    assert np.array_equal(x_requests, x_pipeline)
    for model_dir in MODELS:
        pred = trained.predictor(model_dir)
        scores = np.array(
            [o["fraud_score"] for i in range(0, len(reqs), 256) for o in pred.predict(reqs[i : i + 256])]
        )
        file = trained.dev_predictions(model_dir)
        assert file["row_id"].tolist() == ids
        assert np.array_equal(scores, file["score"].to_numpy()), model_dir
        one = [pred.predict([reqs[j]])[0]["fraud_score"] for j in (0, 1, len(reqs) - 1)]
        assert one == [scores[0], scores[1], scores[-1]]  # independent of the batch


# --------------------------------------------------------------------------- U02-S8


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


_ENTRY_TYPE = pa.struct(
    [
        ("tx_time", pa.string()),
        ("amount", pa.float64()),
        ("label", pa.int64()),
        ("label_observed_at", pa.string()),
    ]
)
BATCH_SCHEMA = pa.schema(
    [
        ("row_id", pa.string()),
        ("tx_time", pa.string()),
        ("customer_id", pa.string()),
        ("terminal_id", pa.string()),
        ("amount", pa.float64()),
        ("customer_history", pa.list_(_ENTRY_TYPE)),
        ("terminal_history", pa.list_(_ENTRY_TYPE)),
    ]
)


@pytest.mark.timeout(900)
def test_online_records_and_batch_agree(trained: Trained, tmp_path: Path) -> None:
    from mlops_factory.batch.run import run_batch

    root = trained.copy(tmp_path)
    paths = FactoryPaths(root)
    digest = trained.frozen["hgb"]
    ids, reqs = fraud_project.dev_requests(root, np.arange(0, 48))
    local = trained.predictor("hgb").predict(reqs)
    marker = "ZZMARKER4"
    bad = copy.deepcopy(reqs[3])
    bad["customer_id"] = marker
    bad["terminal_history"].append(
        _entry(canonical_time(pd.Timestamp(bad["tx_time"]) + DAY))
    )  # after tx_time

    port = _free_port()
    log = tmp_path / "worker.log"
    cmd = [sys.executable, "-m", "mlops_factory.serving.worker", "--candidate", digest, "--port", str(port)]
    with log.open("wb") as fh:
        proc = subprocess.Popen(
            cmd, stdout=fh, stderr=subprocess.STDOUT, env={**os.environ, "FACTORY_PROJECT_ROOT": str(root)}
        )
    online: list[dict[str, Any]] = []
    keys = []
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=120.0) as client:
            ready = _wait_ready(client, proc)
            assert ready["candidate"] == digest and ready["case"] == CASE
            for k in range(0, len(reqs), 8):  # well under the 1 MiB body limit
                key = f"u02-s8-{k}"
                r = client.post(
                    "/v1/predict", json={"records": reqs[k : k + 8]}, headers={"Idempotency-Key": key}
                )
                assert r.status_code == 200, r.text
                body = r.json()
                assert body["candidate"] == digest
                online += body["predictions"]
                keys.append(key)
            rejected = client.post("/v1/predict", json={"records": [bad]})
            assert rejected.status_code == 422
            assert {e["field"] for e in rejected.json()["errors"]} == {"terminal_history"}
    finally:
        proc.terminate()
        try:
            proc.wait(30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(10)
    assert online == local  # the served Predictor is the frozen one: identical values
    # every accepted request has a durable record and one event per record (S02)
    conn = sqlite3.connect(paths.control_db)
    conn.row_factory = sqlite3.Row
    try:
        states = {r["idempotency_key"]: r["state"] for r in conn.execute("SELECT * FROM prediction_requests")}
        events = [
            json.loads(r["event_json"]) for r in conn.execute("SELECT event_json FROM prediction_events")
        ]
        table_text = "\n".join(
            json.dumps(dict(r), default=str) for r in conn.execute("SELECT * FROM prediction_events")
        )
    finally:
        conn.close()
    assert all(states.get(k) == "ok" for k in keys)
    assert len([e for e in events if e["idempotency_key"] in set(keys)]) == len(reqs)
    assert marker not in log.read_text() and marker not in table_text  # raw inputs are not logged

    # batch (S03) on the same requests gives the same outputs
    table = pa.Table.from_pylist(
        [{"row_id": i, **r} for i, r in zip(ids, reqs, strict=True)], schema=BATCH_SCHEMA
    )
    inp = tmp_path / "dev.parquet"
    pq.write_table(table, inp)
    result = run_batch(paths, BatchRequest(case=CASE, candidate=digest, input_path=inp, chunk_rows=20))
    assert result.state == "completed" and result.output_manifest is not None, result
    man = json.loads(result.output_manifest.read_text())
    out = pq.read_table(result.output_manifest.parent / man["output_file"]).to_pylist()
    assert [o.pop("row_id") for o in out] == ids
    assert out == online
    assert man["candidate"] == digest and man["model_version"] == ready["model_version"]
    # the record the server rejects is a failed row in batch (the contract tolerates none)
    one = pa.Table.from_pylist([{"row_id": "x1", **bad}], schema=BATCH_SCHEMA)
    pq.write_table(one, tmp_path / "bad.parquet")
    failed = run_batch(paths, BatchRequest(case=CASE, candidate=digest, input_path=tmp_path / "bad.parquet"))
    assert failed.state == "tolerance_exceeded" and failed.failed_manifest is not None
    entries = json.loads(failed.failed_manifest.read_text())["entries"]
    assert [e["row_id"] for e in entries] == ["x1"] and {e["field"] for e in entries[0]["errors"]} == {
        "terminal_history"
    }
    assert marker not in failed.failed_manifest.read_text()


# --------------------------------------------------------------------------- U02-S9


@pytest.mark.timeout(900)
def test_smoke_fraud_runs_end_to_end(tmp_path: Path) -> None:
    env = {**os.environ, "FACTORY_PROJECT_ROOT": str(ROOT), "TMPDIR": str(tmp_path)}
    out = subprocess.run(
        [
            sys.executable,
            "-m",
            "mlops_factory.cli.main",
            "smoke",
            "--case",
            "fraud_demo",
            "--profile",
            "lite",
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert out.returncode == 0, out.stderr[-3000:]
    report = json.loads(out.stdout[out.stdout.index("{") :])
    assert report["case"] == CASE and "not performance evidence" in report["data"]
    assert set(report["models"]) == set(MODELS)
    for model in report["models"].values():
        assert model["candidate"].startswith("sha256:") and isinstance(model["model_version"], int)
        assert model["predicted"] == 32 and 0 <= model["review_recommended"] <= 32
        assert model["matches_dev_predictions"] is True
    assert list(tmp_path.iterdir()) == []  # the temporary project was removed


# --------------------------------------------------------------------------- U02 review regressions


def test_params_cannot_record_a_human_decision(trained: Trained, tmp_path: Path) -> None:
    """Review finding 1: statuses are derived from the protected contracts, never copied from params."""
    from mlops_factory.cases.fraud_demo.candidate import check_decisions
    from mlops_factory.lineage.freeze import FreezeRefused

    root = trained.copy(tmp_path)
    store = fraud_project.local_store(root)
    work = fraud_project.work(root)
    before = {d: digest_file(work / "model" / d / "train.json") for d in MODELS}
    for key, claim in (
        ("review_cap_status", "approved_by_business_owner"),
        ("missed_fraud_cost_status", "decided_by_business_owner"),
    ):
        with pytest.raises(fp.TrainError, match=rf"params train\.{key}"):
            fraud_project.train(root, store, overrides={key: claim})
    assert before == {d: digest_file(work / "model" / d / "train.json") for d in MODELS}  # nothing written
    pending = trained.doc("hgb")
    assert pending["review_cap"]["autonomy_contract"] == "pending"
    assert pending["loss_assumption"]["business_contract"] == "unknown"

    # the owners decide, in the protected contracts: the cost in business.yaml, the review capacity as
    # an autonomy.yaml human decision naming the params value
    contracts = root / "contracts" / "cases" / CASE
    business = yaml.safe_load((contracts / "business.yaml").read_text())
    business["loss_assumptions"][0]["value"] = 20.0
    (contracts / "business.yaml").write_text(yaml.safe_dump(business, sort_keys=False, allow_unicode=True))
    autonomy = yaml.safe_load((contracts / "autonomy.yaml").read_text())
    autonomy["human_decisions"].append(
        {
            "item": "daily-review-cap",
            "description": "日次レビュー容量（devの1日の中央値に対する割合）を2%とする",
            "owner_role": "business_owner",
            "status": "decided",
            "decided_by": "local-operator",
            "decided_at": "2026-11-16T00:00:00Z",
            "value_ref": "pipelines/fraud_demo/params.yaml train.review_share=0.02",
        }
    )
    (contracts / "autonomy.yaml").write_text(yaml.safe_dump(autonomy, sort_keys=False, allow_unicode=True))
    # a model trained under the pending contracts can no longer be frozen
    with pytest.raises(FreezeRefused) as refused:
        freeze_candidate(root, "hgb", store, request_id=REQUEST, budget_reservation_id=RESERVATION)
    assert refused.value.reason == "source_mismatch"
    # params still claiming "pending" after the decision are refused as well
    with pytest.raises(fp.TrainError, match="review_cap_status"):
        fraud_project.train(root, store)
    # a decided review share different from params is refused
    with pytest.raises(fp.TrainError, match="review_share differs"):
        fraud_project.train(
            root,
            store,
            overrides={"review_share": 0.03, "review_cap_status": None, "missed_fraud_cost_status": None},
        )
    docs = fraud_project.train(
        root, store, overrides={"review_cap_status": None, "missed_fraud_cost_status": None}
    )
    decided = {
        "review_cap_status": "approved_by_business_owner_2026-11-16",
        "threshold_status": "derived_on_dev_from_the_approved_review_cap",
        "missed_fraud_cost_status": "decided_in_business_contract",
    }
    for model_dir, doc in docs.items():
        assert {k: doc["threshold"][k] for k in decided} == decided, model_dir
        assert doc["loss_assumption"]["business_contract"] == "decided"
        assert doc["review_cap"] == {
            "review_share": 0.02,
            "daily_review_cap": doc["threshold"]["daily_review_cap"],
            "status": decided["review_cap_status"],
            "autonomy_contract": "decided",
        }
        run = store.get_run(doc["mlflow_run_id"])
        assert {k: run.params[k] for k in decided} == decided
        assert (run.params["loss_assumption_contract"], run.params["review_cap_contract"]) == (
            "decided",
            "decided",
        )
    fc = freeze_candidate(root, "hgb", store, request_id=REQUEST, budget_reservation_id=RESERVATION)
    assert {k: fc.manifest.inference_config[k] for k in decided} == decided
    # freeze re-derives the statuses: a status not given by the contracts is refused
    tampered = copy.deepcopy(docs["hgb"])
    tampered["threshold"]["review_cap_status"] = "proposal_pending_business_owner"
    with pytest.raises(FreezeRefused) as stale:
        check_decisions(root, tampered)
    assert stale.value.reason == "inconsistent_inputs"


def _leaking_aggregates(h: ft.History, rows: np.ndarray, real: Any) -> tuple[Any, dict[str, np.ndarray], int]:
    """A feature builder that, for `rows`, counts the terminal's *final* fraud labels of the last 14
    days (labels not yet observed at the row's time): the leak the probe-only check missed."""
    lab_final, _ = ft.labels_at(h, ft.NO_OBS - 1)
    honest = real(h, None)
    leaked = {k: v.copy() for k, v in honest.items()}
    for i in rows:
        t = h.t_us[i]
        m = (h.terminal == h.terminal[i]) & (h.t_us < t) & (h.t_us >= t - 14 * ft.US_PER_DAY)
        leaked["term_fraud_14d"][i] = int((lab_final[m] == 1).sum())
        leaked["term_labeled_14d"][i] = int((lab_final[m] >= 0).sum())
    changed = int((leaked["term_fraud_14d"] != honest["term_fraud_14d"]).sum())

    def leaking(hh: ft.History, idx: np.ndarray | None = None) -> dict[str, np.ndarray]:
        if len(hh) != len(h):
            return dict(real(hh, idx))
        sel = np.arange(len(h)) if idx is None else np.asarray(idx)
        return {k: v[sel].copy() for k, v in leaked.items()}

    return leaking, leaked, changed


def test_a_leak_in_any_fitted_or_dev_row_stops_training(
    trained: Trained, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review finding 2: every fitted train row and every dev row is checked, not only the probes."""
    root = trained.copy(tmp_path)
    inputs = fraud_project.history(root)
    h = inputs.history
    probes = ft.probe_rows(inputs.n_train, inputs.n_dev)
    real = ft.history_aggregates
    store = fraud_project.local_store(root)
    work = fraud_project.work(root)
    before = {d: digest_file(work / "model" / d / "train.json") for d in MODELS}
    for name, part in (("train", inputs.train_idx), ("dev", inputs.dev_idx)):
        rows = np.setdiff1d(part, probes)
        leaking, leaked, changed = _leaking_aggregates(h, rows, real)
        assert changed > 0, name
        # the probes alone do not see it: the leak is only in rows that are not probes
        assert ft.check_point_in_time(h, leaked, probes.tolist()) == len(probes)
        monkeypatch.setattr(ft, "history_aggregates", leaking)
        with pytest.raises(va.LeakageError, match="as-of request"):
            fraud_project.train(root, store)
        monkeypatch.undo()
    assert before == {d: digest_file(work / "model" / d / "train.json") for d in MODELS}  # nothing written
    # the parity check covers exactly the fitted rows and the dev rows
    honest = real(h, None)
    fit_rows = trained.doc("hgb")["fit"]["rows"]
    assert trained.doc("hgb")["asof_check"]["request_parity_rows"] == fit_rows + inputs.n_dev
    assert ft.check_request_parity(h, honest, inputs.dev_idx) == inputs.n_dev


def test_one_thread_limits_restore_in_any_order(trained: Trained) -> None:
    """Review finding 3: overlapping limits leave OpenMP as it was; the limit is per thread."""
    import threading

    from threadpoolctl import threadpool_info

    def omp() -> list[int]:
        return [int(i["num_threads"]) for i in threadpool_info() if i["user_api"] == "openmp"]

    original = omp()
    assert original  # scikit-learn's OpenMP runtime is loaded
    one = [1] * len(original)
    a, b = models.one_thread(), models.one_thread()
    a.__enter__()
    b.__enter__()
    assert omp() == one
    a.__exit__(None, None, None)  # the first user leaves while the second is still inside
    assert omp() == one
    b.__exit__(None, None, None)
    assert omp() == original
    with models.one_thread(), models.one_thread():  # nested
        assert omp() == one
    assert omp() == original

    seen: dict[str, list[int]] = {}

    def worker() -> None:
        seen["before"] = omp()
        with models.one_thread():
            seen["inside"] = omp()
        seen["after"] = omp()

    with models.one_thread():
        t = threading.Thread(target=worker)
        t.start()
        t.join()
        assert omp() == one
    assert seen["inside"] == one and seen["before"] == seen["after"]
    assert omp() == original
    # the thread count does not change the scores (the frozen HGB scored with and without the limit)
    scorer = models.load_scorer(
        models.HGB, fraud_project.work(trained.root) / "model" / "hgb" / "model.skops"
    )
    assert isinstance(scorer, models.HGBScorer)
    inputs = fraud_project.history(trained.root)
    x, _ = ft.features_of(inputs.history, inputs.dev_idx)
    limited = scorer.score(x)
    unlimited = scorer.model.predict_proba(pd.DataFrame(x, columns=list(ft.FEATURE_NAMES)))[:, 1]
    assert np.array_equal(limited, unlimited)
    assert np.array_equal(limited, trained.dev_predictions("hgb")["score"].to_numpy())


def test_time_strings_with_newlines_or_non_ascii_digits_are_rejected(trained: Trained) -> None:
    """Review finding 4 (parse_time is ASCII-only with fullmatch): such times are InvalidInput."""
    _, (good,) = fraud_project.dev_requests(trained.root, np.array([200]))
    entry = next(j for j, e in enumerate(good["customer_history"]) if e["label"] is not None)
    bad_times = [
        good["tx_time"] + "\n",
        good["tx_time"].replace("2026", "٢٠٢٦"),  # Arabic-Indic digits
        good["tx_time"].replace("2026", "２０２６"),  # full-width digits
        " " + good["tx_time"],
        good["tx_time"].replace("T", "t"),
    ]
    pred = trained.predictor("hgb")
    assert len(pred.predict([good])) == 1
    for bad in bad_times:
        rec = {**good, "tx_time": bad}
        with pytest.raises(InvalidInput) as info:
            pred.predict([rec])
        assert [(e["field"], "UTC time string" in e["error"]) for e in info.value.errors] == [
            ("tx_time", True)
        ]
        for side, field_name in (("customer_history", "label_observed_at"), ("customer_history", "tx_time")):
            rec = copy.deepcopy(good)
            rec[side][entry][field_name] = bad
            with pytest.raises(InvalidInput) as info:
                pred.predict([rec])
            assert any(e["field"] == side and "UTC time string" in e["error"] for e in info.value.errors), (
                bad,
                field_name,
            )
            assert bad.strip() not in " ".join(e["error"] for e in info.value.errors)  # no value in the error


def test_stage_deps_cover_every_imported_module_that_changes_values(tmp_path: Path) -> None:
    """Review finding 5: what the stages import and that changes logged values is a dependency and part
    of the code digest (and so of every trial key); the rest is listed here with the reason."""
    not_values = {
        "src/mlops_factory/__init__.py": "package marker",
        "src/mlops_factory/_psutil_compat.py": "psutil SystemError as AccessDenied (H02-R2)",
        "src/mlops_factory/cases/__init__.py": "entry-point dispatch (case_module)",
        "src/mlops_factory/caseids.py": "the table of case ids (membership check of case_module)",
        "src/mlops_factory/contracts/__init__.py": "package marker",
        "src/mlops_factory/contracts/base.py": "contract field types (the contract files are dependencies)",
        "src/mlops_factory/contracts/contracts.py": "contract models and validation",
        "src/mlops_factory/contracts/manifests.py": "manifest models (records, not values)",
        "src/mlops_factory/contracts/registry.py": "contract loading",
        "src/mlops_factory/contracts/tasks.py": "task models imported by the registry",
        "src/mlops_factory/contracts/experiment_diff.py": "C03 v1->v2 diff and tuning checks (validation)",
        "src/mlops_factory/contracts/pipeline_spec.py": "C03 pipeline.spec models and cache key (validation)",
        "src/mlops_factory/data/__init__.py": "package marker",
        "src/mlops_factory/evaluation/__init__.py": "package marker",
        "src/mlops_factory/interfaces/__init__.py": "package marker",
        "src/mlops_factory/interfaces/evaluation.py": "metric protocol and prediction-file layout types",
        "src/mlops_factory/interfaces/predictor.py": "the InvalidInput exception class",
        "src/mlops_factory/paths.py": "path layout",
        "src/mlops_factory/pipelines/__init__.py": "package marker",
        "src/mlops_factory/skops_io.py": "imports skops without torch",
    }
    script = (
        "import sys, json\n"
        "from pathlib import Path\n"
        "import mlops_factory.pipelines.stage, mlops_factory.cases.fraud_demo.pipeline\n"
        "import mlops_factory.cases.fraud_demo.requests\n"
        "root = Path.cwd().resolve()\n"
        "mods = [m for n, m in list(sys.modules.items()) if n.startswith('mlops_factory')]\n"
        "files = [Path(m.__file__).resolve() for m in mods if getattr(m, '__file__', None)]\n"
        "print(json.dumps(sorted(str(f.relative_to(root)) for f in files)))\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", script], cwd=ROOT, capture_output=True, text=True, timeout=600
    )
    assert out.returncode == 0, out.stderr[-2000:]
    loaded = set(json.loads(out.stdout.strip().splitlines()[-1]))
    for stage_name in ("train", "predict_dev"):
        deps = {*STAGE_DEPS[stage_name], *fp.GENERIC_CODE}
        assert loaded - deps - set(not_values) == set(), stage_name
        assert not set(not_values) & deps
        for shared in (
            "src/mlops_factory/evaluation/metrics.py",
            "src/mlops_factory/interfaces/cases.py",
            "src/mlops_factory/canonical.py",
        ):
            assert shared in deps and shared in loaded
    # the code digest (and the trial key) change when shared code the stages use changes
    root = fraud_project.make_project(tmp_path)
    spec_deps = stage_deps(root, CASE)
    assert {"src/mlops_factory/interfaces/cases.py", "contracts/cases/fraud_demo/autonomy.yaml"} <= set(
        spec_deps["train"]["deps"]
    )
    tp = {**fraud_project.params(root)["train"], "review_cap_status": "x", "missed_fraud_cost_status": "y"}
    files = {"train": "sha256:" + "a" * 64}
    first = fp.code_digest(root)
    key = fp.trial_key("hgb", files, ["tx_time"], tp, first)
    for rel in (
        "src/mlops_factory/interfaces/cases.py",
        "src/mlops_factory/evaluation/metrics.py",
        "contracts/cases/fraud_demo/autonomy.yaml",
    ):
        target = root / rel
        original = target.read_bytes()
        target.write_bytes(original + b"\n# changed\n")
        changed = fp.code_digest(root)
        assert changed != first and fp.trial_key("hgb", files, ["tx_time"], tp, changed) != key, rel
        target.write_bytes(original)
    assert fp.code_digest(root) == first
