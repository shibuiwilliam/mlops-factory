"""U04: recommendation (next basket) — cleaning, popularity / item-cosine / SVD, ranking evaluation,
Predictor, online + batch.

Every project is a temporary copy built from the synthetic Online Retail look-alike of
`mlops_factory.testing.recommendation_demo` (structure checks only, never performance evidence). The
pipeline scenario runs the real pipeline workflow (Temporal); the other scenarios call the same stage
functions in-process (one trained-and-frozen project per module and worker) and record to a local MLflow
SQLite file. Expected values are computed here from the split files with plain pandas/Python,
independently of the adapter's own aggregation.
"""

from __future__ import annotations

import copy
import json
import math
import os
import shutil
import socket
import sqlite3
import subprocess
import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from mlops_factory.batch.run import run_batch
from mlops_factory.canonical import digest_file, digest_json
from mlops_factory.cases.recommendation_demo import MODELS, STAGE_DEPS, cleaning, evaldata
from mlops_factory.cases.recommendation_demo import data as dt
from mlops_factory.cases.recommendation_demo import pipeline as rp
from mlops_factory.cases.recommendation_demo.candidate import freeze_candidate, load_frozen
from mlops_factory.cases.recommendation_demo.predictor import RecommendationPredictor, history_input
from mlops_factory.cases.recommendation_demo.requests import RequestBuilder, requests_table
from mlops_factory.contracts.contracts import EvaluationContract
from mlops_factory.contracts.manifests import CandidateManifest
from mlops_factory.contracts.registry import load_document
from mlops_factory.data import cases as d02
from mlops_factory.evaluation import bootstrap as bs
from mlops_factory.evaluation import metrics as lib
from mlops_factory.evaluation.thresholds import propose_thresholds
from mlops_factory.interfaces.batch import BatchRequest
from mlops_factory.interfaces.cases import (
    MAX_BATCH,
    RECO_FALLBACKS,
    RECO_MAX_HISTORY_LINES,
    RECO_MAX_K,
    input_schema,
    output_schema,
    parse_time,
)
from mlops_factory.interfaces.predictor import InvalidInput, Predictor, PredictorLoadError, resolve_loader
from mlops_factory.lineage.freeze import FrozenCandidate, bundle_object_digest, verify_candidate
from mlops_factory.objects import object_dir
from mlops_factory.paths import FactoryPaths
from mlops_factory.pipelines.runner import run
from mlops_factory.testing import recommendation_demo as reco_project
from mlops_factory.testing.pipeline_spec import stage_deps
from mlops_factory.tracking.mlflow_adapter import TAG_BASELINE, TAG_TRIAL, MlflowTracking

ROOT = Path(__file__).resolve().parents[2]
CASE = "recommendation_demo"
PKG = "src/mlops_factory/cases/recommendation_demo"
MARKER = "ZZMARKER4"  # a raw request value that must never appear in records, logs or errors


# --------------------------------------------------------------------------- project helpers


@dataclass
class Trained:
    root: Path
    paths: FactoryPaths
    store: MlflowTracking
    docs: dict[str, dict[str, Any]]
    frozen: dict[str, FrozenCandidate]
    predictors: dict[str, RecommendationPredictor]
    ids: list[str]
    requests: list[dict[str, Any]]

    def split(self, name: str) -> pd.DataFrame:
        return reco_project.split_lines(self.root, name)

    def dev_predictions(self, model_dir: str) -> pd.DataFrame:
        return pd.read_parquet(reco_project.work(self.root) / "predictions" / model_dir / "dev.parquet")

    def evaluation_contract(self) -> EvaluationContract:
        doc = load_document(
            self.root / "contracts/cases/recommendation_demo/evaluation.yaml", expect=EvaluationContract
        )
        assert isinstance(doc, EvaluationContract)
        return doc


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Trained]:
    """One trained-and-frozen project shared (read-only) by the scenarios of one worker."""
    root = reco_project.make_project(tmp_path_factory.mktemp("u04-trained"))
    reco_project.stage_inputs(root)
    store = reco_project.local_store(root)
    docs = reco_project.train(root, store)
    frozen = {
        m: freeze_candidate(root, m, store, request_id="req-u04-test", budget_reservation_id="res-u04-test")
        for m in MODELS
    }
    paths = FactoryPaths(root)
    ids, requests = reco_project.dev_requests(root)
    yield Trained(
        root,
        paths,
        store,
        docs,
        frozen,
        {m: load_frozen(paths, f.digest) for m, f in frozen.items()},
        ids,
        requests,
    )


def popularity_of(train: pd.DataFrame) -> tuple[dict[str, int], int, list[str]]:
    """Independent popularity: distinct train invoices per stock code, and its fixed order."""
    counts = {str(k): int(v) for k, v in train.groupby("StockCode")["InvoiceNo"].nunique().items()}
    order = sorted(counts, key=lambda c: (-counts[c], c))
    return counts, int(train["InvoiceNo"].nunique()), order


def first_baskets(train: pd.DataFrame, dev: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Independent truth: per dev customer, the first dev invoice (by time, then number)."""
    known = set(train["CustomerID"].dropna().astype(str))
    out: dict[str, dict[str, Any]] = {}
    for cust, g in dev[dev["CustomerID"].notna()].groupby(dev["CustomerID"].astype(str)):
        first = min(zip(g["InvoiceDate"], g["InvoiceNo"], strict=True))
        lines = g[(g["InvoiceDate"] == first[0]) & (g["InvoiceNo"] == first[1])]
        out[f"{cust}:{first[1]}"] = {
            "customer": cust,
            "as_of": first[0],
            "relevant": sorted(set(lines["StockCode"].astype(str))),
            "known": cust in known,
        }
    return out


def ranking_order_ok(items: list[str], scores: list[float], pop: dict[str, int]) -> bool:
    keys = [(-s, -pop[i], i) for i, s in zip(items, scores, strict=True)]
    return keys == sorted(keys)


def line(inv: str, when: str, code: str, qty: int = 1, price: float = 1.0) -> dict[str, Any]:
    return {"invoice_no": inv, "invoice_date": when, "stock_code": code, "quantity": qty, "unit_price": price}


# --------------------------------------------------------------------------- U04-S1


def test_cleaning_rules_are_counted_and_reported(trained: Trained) -> None:
    raw = reco_project.fixture_lines()
    # independent expectation: the first applicable reason per line, in the documented order
    expected = dict.fromkeys(cleaning.REASONS, 0)
    for inv, code, qty, price, cust in zip(
        raw["InvoiceNo"], raw["StockCode"], raw["Quantity"], raw["UnitPrice"], raw["CustomerID"], strict=True
    ):
        if str(inv).upper().startswith("C"):
            expected["cancelled_invoice"] += 1
        elif str(code) in {"POST", "M"}:
            expected["non_product_code"] += 1
        elif qty <= 0:
            expected["non_positive_quantity"] += 1
        elif price <= 0:
            expected["non_positive_price"] += 1
        elif cust is None or (isinstance(cust, float) and math.isnan(cust)):
            expected["missing_customer_id"] += 1
    assert all(v > 0 for v in expected.values()), expected  # every rule is exercised
    rep = cleaning.report(cleaning.frame_reasons(raw)).as_dict()
    assert {r: e["count"] for r, e in rep["excluded"].items()} == expected
    assert rep["lines"] == len(raw) and rep["kept"] + sum(expected.values()) == len(raw)
    for reason, entry in rep["excluded"].items():
        assert entry["ratio"] == expected[reason] / len(raw)
    # the model's non-product rule is the one the D02 split applied
    assert cleaning.NON_PRODUCT.pattern == d02.NON_PRODUCT.pattern

    # the train stage reports its own counts on the train lines and the D02 exclusions with bounds
    man = json.loads(
        (trained.paths.data / "manifests" / "recommendation_demo-split.manifest.json").read_text()
    )
    d02_counts = {e["reason"]: e["count"] for e in man["exclusions"]}
    train_split = trained.split("train")
    for model_dir, doc in trained.docs.items():
        rep_train = doc["cleaning"]["train"]
        assert rep_train["lines"] == len(train_split) and rep_train["kept"] == len(train_split)  # D02-clean
        upstream = doc["cleaning"]["upstream_d02"]
        assert {r: e["count"] for r, e in upstream["exclusions"].items()} == d02_counts
        assert upstream["rows_kept"] == man["row_count"] and upstream["overlapping_reasons"] is True
        for reason, entry in upstream["exclusions"].items():
            lo, hi = entry["share_of_raw_lines_bounds"]
            assert lo <= d02_counts[reason] / len(raw) <= hi, reason  # the true share lies in the bounds
        run = trained.store.get_run(doc["mlflow_run_id"])
        for reason, count in d02_counts.items():
            assert run.params[f"cleaning.d02.{reason}"] == str(count), model_dir

    # behaviour: excluded lines in a request change nothing; a history of only such lines falls back
    known = next(r for r in trained.requests if len(r["history"]) >= 3)
    first = parse_time(known["history"][0]["invoice_date"])
    early = (first - pd.Timedelta(days=3)).strftime("%Y-%m-%dT%H:%M:%S.000000Z")
    hist0 = known["history"][0]["stock_code"]
    dirty = [
        line(f"C{MARKER}", early, hist0, qty=-4),  # a cancellation
        line("x1", early, "POST", price=18.0),  # postage
        line("x2", early, hist0, qty=0),  # zero quantity
        line("x3", early, hist0, price=0.0),  # zero price
        line("x4", early, "99999-NEW"),  # not in the train catalog
    ]
    with_dirty = {**known, "history": dirty + known["history"]}
    only_dirty = {**known, "history": dirty}
    _counts, _, pop_order = popularity_of(train_split)
    for model_dir, pred in trained.predictors.items():
        clean_out, dirty_out, only = pred.predict([known, with_dirty, only_dirty])
        assert dirty_out == clean_out, model_dir
        assert only["fallback"] == "no_usable_history" and only["items"] == pop_order[: known["k"]]
    idx, _w, excluded = history_input(
        [
            (x["invoice_no"], parse_time(x["invoice_date"]), x["stock_code"], x["quantity"], x["unit_price"])
            for x in dirty
        ],
        trained.predictors["baseline"].ranker.catalog.index(),
    )
    assert idx.size == 0 and excluded == {
        "cancelled_invoice": 1,
        "non_product_code": 1,
        "non_positive_quantity": 1,
        "non_positive_price": 1,
        "outside_catalog": 1,
    }
    # R2: the builder passes uncleaned lines (here from the raw lines, cancellations included)
    raw_lines = raw.assign(InvoiceDate=pd.to_datetime(raw["InvoiceDate"]).dt.tz_localize("UTC"))
    builder = RequestBuilder(raw_lines)
    cancelled = raw_lines[raw_lines["InvoiceNo"].str.startswith("C") & raw_lines["CustomerID"].notna()]
    cust = str(cancelled["CustomerID"].iloc[0])
    req = builder.request(cust, pd.Timestamp("2011-12-01", tz="UTC"))
    assert any(x["invoice_no"].startswith("C") for x in req["history"])
    assert len(req["history"]) == int(
        ((raw_lines["CustomerID"] == cust) & (raw_lines["InvoiceDate"] < "2011-12-01")).sum()
    )


# --------------------------------------------------------------------------- U04-S2


def test_top_k_covers_the_train_catalog_with_a_fixed_tie_break(trained: Trained) -> None:
    train = trained.split("train")
    counts, _n, pop_order = popularity_of(train)
    codes = sorted(counts)
    assert len(set(counts.values())) < len(counts)  # popularity ties exist: the tie-break is exercised
    known = [r for r in trained.requests if r["history"]]
    for model_dir, fc in trained.frozen.items():
        cfg = fc.manifest.inference_config
        assert cfg["catalog_size"] == len(codes) and cfg["catalog_digest"] == digest_json(codes)
        pred = trained.predictors[model_dir]
        assert pred.catalog == codes
        full = pred.predict([{**r, "k": RECO_MAX_K} for r in known[:8]])
        for out in full:
            # the whole train catalog is ranked: min(k, catalog size) distinct items, each once
            assert len(out["items"]) == min(RECO_MAX_K, len(codes)) == len(set(out["items"]))
            assert set(out["items"]) == set(codes)
            assert all(type(s) is float and math.isfinite(s) for s in out["scores"])
            assert out["scores"] == sorted(out["scores"], reverse=True)
            # equal scores are ordered by train popularity, then by stock code
            assert ranking_order_ok(out["items"], out["scores"], counts), model_dir
        # deterministic, and the same alone or in a batch
        assert pred.predict([{**r, "k": RECO_MAX_K} for r in known[:8]]) == full
        assert [pred.predict([{**r, "k": RECO_MAX_K}])[0] for r in known[:3]] == full[:3]
        # no duplicates anywhere in the dev prediction file
        dev = trained.dev_predictions(model_dir)
        assert all(len(set(items)) == len(items) == 10 for items in dev["items"])
    # the popularity baseline ranks every known customer by popularity
    base = trained.predictors["baseline"].predict(known[:5])
    assert all(o["items"] == pop_order[:10] and o["fallback"] == "none" for o in base)
    # personal models: repeat purchases are allowed (and found), and rankings differ from popularity
    for model_dir in ("item-cosine", "svd-32"):
        outs = trained.predictors[model_dir].predict(known)
        bought = [{x["stock_code"] for x in r["history"]} for r in known]
        assert any(set(o["items"]) & b for o, b in zip(outs, bought, strict=True)), model_dir
        assert any(o["items"] != pop_order[:10] for o in outs), model_dir


def test_unknown_customers_fall_back_to_popularity(trained: Trained) -> None:
    train = trained.split("train")
    counts, n_baskets, pop_order = popularity_of(train)
    known = next(r for r in trained.requests if r["history"])
    requests = {
        "null_id": {**known, "customer_id": None, "history": []},
        "new_id_no_history": {**known, "customer_id": "99999", "history": []},
        "known_id_unusable": {
            **known,
            "history": [line("C1", "2011-01-03T10:00:00.000000Z", pop_order[0], qty=-1)],
        },
        "known_id_usable": known,
    }
    want_reason = {
        "null_id": "unknown_customer",
        "new_id_no_history": "no_usable_history",
        "known_id_unusable": "no_usable_history",
        "known_id_usable": "none",
    }
    for model_dir, pred in trained.predictors.items():
        outs = dict(zip(requests, pred.predict(list(requests.values())), strict=True))
        for name, out in outs.items():
            assert out["fallback"] == want_reason[name], (model_dir, name)
            if want_reason[name] != "none":
                # popularity order with popularity scores (share of train baskets), any customer
                assert out["items"] == pop_order[:10], (model_dir, name)
                assert out["scores"] == [counts[c] / n_baskets for c in pop_order[:10]]
        # dev cold-start subjects have no history before their first basket: popularity, with reason
        dev = trained.dev_predictions(model_dir)
        truth = first_baskets(train, trained.split("dev"))
        cold = dev[[not truth[s]["known"] for s in dev["row_id"]]]
        assert len(cold) == len(reco_project.COLD_START)
        assert set(cold["fallback"]) == {"no_usable_history"}
        assert all(list(items) == pop_order[:10] for items in cold["items"])
        known_rows = dev[[truth[s]["known"] for s in dev["row_id"]]]
        assert set(known_rows["fallback"]) == {"none"}


# --------------------------------------------------------------------------- U04-S3


def test_future_only_items_count_as_misses_not_dropped(trained: Trained) -> None:
    train, dev = trained.split("train"), trained.split("dev")
    catalog = set(train["StockCode"].astype(str))
    truth = first_baskets(train, dev)
    future = {s: [i for i in t["relevant"] if i not in catalog] for s, t in truth.items()}
    with_future = {s for s, f in future.items() if f}
    assert (
        with_future
        and any(truth[s]["known"] for s in with_future)
        and any(not truth[s]["known"] for s in with_future)
    )
    n_future = sum(len(f) for f in future.values())
    n_relevant = sum(len(t["relevant"]) for t in truth.values())
    contract = trained.evaluation_contract()
    for model_dir, doc in trained.docs.items():
        d = evaldata.dev_inputs(trained.root, model_dir, contract)
        rel = dict(zip(d.row_ids, d.y_true, strict=True))
        assert set(rel) == set(truth)
        for s, t in truth.items():
            assert sorted(rel[s]) == t["relevant"]  # future-only items stay in the truth
        assert d.outside_catalog_items == n_future and d.relevant_items == n_relevant
        assert doc["dev"]["outside_catalog_items"] == n_future
        assert doc["dev"]["outside_catalog_rate"] == n_future / n_relevant
        # they can never be recommended (catalog only), so they are misses in the denominator
        preds = trained.dev_predictions(model_dir)
        ranked = {s: list(items) for s, items in zip(preds["row_id"], preds["items"], strict=True)}
        assert not any(set(items) - catalog for items in ranked.values())
        kept = float(
            np.mean([len(set(t["relevant"]) & set(ranked[s])) / len(t["relevant"]) for s, t in truth.items()])
        )
        dropped_vals = [
            len(set(t["relevant"]) & set(ranked[s])) / len(set(t["relevant"]) & catalog)
            for s, t in truth.items()
            if set(t["relevant"]) & catalog
        ]
        assert doc["dev_metrics"]["recall_at_10"]["value"] == pytest.approx(kept, abs=1e-12)
        assert kept < float(np.mean(dropped_vals)) or not any(
            set(truth[s]["relevant"]) & set(ranked[s]) for s in with_future
        )
    # implicit feedback: only observed purchases are entries of the fitted matrix (no negatives)
    kept_lines, _ = dt.clean(train)
    cat = dt.build_catalog(kept_lines)
    customers = sorted(set(kept_lines["CustomerID"].astype(str)))
    m = dt.interaction_matrix(kept_lines, cat, customers)
    pairs = set(zip(kept_lines["CustomerID"].astype(str), kept_lines["StockCode"].astype(str), strict=True))
    assert m.nnz == len(pairs) and (m.data > 0).all()
    assert trained.docs["item-cosine"]["fit"]["subset"]["interactions"] == m.nnz  # 30 < 500: all customers


def test_train_and_dev_baskets_do_not_overlap(trained: Trained, tmp_path: Path) -> None:
    train, dev = trained.split("train"), trained.split("dev")
    assert not set(train["InvoiceNo"]) & set(dev["InvoiceNo"])
    for doc in trained.docs.values():
        assert doc["dev"]["basket_overlap_train_dev"] == 0 and doc["dev"]["subject_basket_in_history"] == 0
    # no request holds a line of its own (predicted) basket or any line at/after as_of
    truth = first_baskets(train, dev)
    for sid, req in zip(trained.ids, trained.requests, strict=True):
        invoice = sid.split(":", 1)[1]
        as_of = parse_time(req["as_of"])
        assert all(
            x["invoice_no"] != invoice and parse_time(x["invoice_date"]) < as_of for x in req["history"]
        )
        assert parse_time(req["as_of"]) == truth[sid]["as_of"].to_pydatetime()

    # an invoice present in both train and dev is refused before anything is fitted
    work = tmp_path / "work"
    shutil.copytree(reco_project.work(trained.root) / "features", work / "features")
    shutil.copy(reco_project.work(trained.root) / "features.json", work / "features.json")
    feats_train = pd.read_parquet(work / "features" / "train.parquet")
    feats_dev = pd.read_parquet(work / "features" / "dev.parquet")
    leaked = feats_train[feats_train["InvoiceNo"] == feats_train["InvoiceNo"].iloc[-1]]
    pd.concat([feats_dev, leaked], ignore_index=True).to_parquet(
        work / "features" / "dev.parquet", index=False
    )
    with pytest.raises(rp.TrainError, match="both train and dev"):
        rp.prepare(work)


# --------------------------------------------------------------------------- U04-S4


def test_dev_ranking_metrics_with_customer_block_ci(trained: Trained) -> None:
    train, dev = trained.split("train"), trained.split("dev")
    truth = first_baskets(train, dev)
    contract = trained.evaluation_contract()
    ci = contract.ci
    assert ci.method == "cluster_bootstrap" and ci.cluster_key == "CustomerID"
    size = trained.frozen["baseline"].manifest.inference_config["catalog_size"]
    assert isinstance(size, int)
    for model_dir, doc in trained.docs.items():
        m = doc["dev_metrics"]
        preds = trained.dev_predictions(model_dir)
        sids = list(preds["row_id"])
        y = lib.as_ranking_array([truth[s]["relevant"] for s in sids])
        p = lib.as_ranking_array([list(i) for i in preds["items"]])
        customers = np.array([truth[s]["customer"] for s in sids], dtype=object)
        known = np.array([truth[s]["known"] for s in sids])
        assert m["subjects"] == len(sids) == len(truth)
        for name in ("recall_at_10", "ndcg_at_10"):
            entry = m[name]
            assert entry["value"] == lib.compute(name, y, p)
            # the customer-block CI is the G01 cluster bootstrap over the same rows and stream
            iv = bs.metric_interval(
                lib.get_metric(name).fn,
                y,
                p,
                sampler=bs.ClusterSampler(customers),
                resamples=ci.resamples,
                level=ci.level,
                seed=0,
                label=f"dev:{name}",
            )
            assert (entry["ci_low"], entry["ci_high"]) == (iv.low, iv.high), (model_dir, name)
            assert entry["method"] == "cluster_bootstrap" and entry["resamples"] == ci.resamples
            assert entry["ci_low"] <= entry["value"] <= entry["ci_high"]
        # coverage is a point value: a resample only loses distinct items, so its bootstrap
        # interval lies below the point estimate and is not reported as a CI
        cov = m["catalog_coverage"]
        assert cov["value"] == lib.catalog_coverage(y, p, catalog_size=float(size))
        assert cov["ci_low"] is None and cov["ci_high"] is None and "subset" in cov["reason"]
        biased = bs.metric_interval(
            lib.catalog_coverage,
            y,
            p,
            sampler=bs.ClusterSampler(customers),
            resamples=200,
            level=ci.level,
            seed=0,
            params={"catalog_size": float(size)},
        )
        assert biased.high is not None and biased.high <= cov["value"]
        # cold-start and known customers are reported separately
        for sname, mask in (("known_customers", known), ("cold_start", ~known)):
            sl = m["slices"][sname]
            assert sl["subjects"] == int(mask.sum()) > 0
            for name in ("recall_at_10", "ndcg_at_10"):
                assert sl[name]["value"] == lib.compute(name, y[mask], p[mask])
                iv = bs.metric_interval(
                    lib.get_metric(name).fn,
                    y[mask],
                    p[mask],
                    sampler=bs.ClusterSampler(customers[mask]),
                    resamples=ci.resamples,
                    level=ci.level,
                    seed=0,
                    label=f"dev:{sname}:{name}",
                )
                assert (sl[name]["ci_low"], sl[name]["ci_high"]) == (iv.low, iv.high)
        assert any("min_samples.subjects" in w for w in m["sample_warnings"])  # 40 < 100: said, not hidden
        run = trained.store.get_run(doc["mlflow_run_id"])
        for name in ("recall_at_10", "ndcg_at_10"):
            assert run.metrics[f"dev.{name}"] == m[name]["value"]
            assert run.metrics[f"dev.{name}.ci_low"] == m[name]["ci_low"]
            assert run.tags[f"dev.{name}.ci"] == "cluster_bootstrap"
        assert run.metrics["dev.catalog_coverage"] == m["catalog_coverage"]["value"]
        assert (
            "dev.catalog_coverage.ci_low" not in run.metrics and run.tags["dev.catalog_coverage.ci"] == "none"
        )
        assert (
            run.metrics["dev.slice.cold_start.recall_at_10"]
            == m["slices"]["cold_start"]["recall_at_10"]["value"]
        )

    # the G01 threshold draft consumes the adapter's dev inputs (subjects checked against dev)
    d = evaldata.dev_inputs(trained.root, "baseline", contract)
    proposal = propose_thresholds(
        contract,
        d.y_true,
        d.scores,
        split="dev",
        source=d.source,
        row_ids=d.row_ids,
        dev_row_ids=d.dev_row_ids,
        paths=trained.paths,
        slices=d.slices,
        clusters=d.clusters,
        metric_params=d.metric_params,
        seed=0,
    )
    assert proposal.metric == "recall_at_10" and proposal.dev_rows_checked
    assert proposal.baseline.value == trained.docs["baseline"]["dev_metrics"]["recall_at_10"]["value"]
    assert proposal.baseline.method == "cluster_bootstrap"


# --------------------------------------------------------------------------- U04-S5


@pytest.mark.slow
@pytest.mark.timeout(900)
def test_pipeline_trains_baseline_and_comparisons_with_mlflow_evidence(tmp_path: Path) -> None:
    root = reco_project.make_project(tmp_path)
    spec_deps = stage_deps(root, CASE)
    for name in ("train", "predict_dev"):
        assert set(STAGE_DEPS[name]) <= set(spec_deps[name]["deps"])
    package = {str(p.relative_to(ROOT)) for p in (ROOT / PKG).glob("*.py")}
    not_train = {f"{PKG}/{m}.py" for m in ("candidate", "predictor", "evaldata", "requests")}
    assert package - set(spec_deps["train"]["deps"]) == not_train

    rec = run(root, CASE)
    assert rec["exit_code"] == 0, rec["stderr_tail"]
    assert rec["ran"] == ["validate", "split", "features", "train", "predict_dev"]

    paths = FactoryPaths(root)
    work = paths.work / CASE
    store = reco_project.local_store(root)
    catalog = sorted(set(reco_project.split_lines(root, "train")["StockCode"]))
    runs = {}
    for model_dir, model_id in MODELS.items():
        doc = json.loads((work / "model" / model_dir / "train.json").read_text())
        found = store.find_runs(TAG_TRIAL, doc["trial_key"])
        assert [r.run_id for r in found] == [doc["mlflow_run_id"]]
        r = found[0]
        runs[model_dir] = r
        assert r.status == "FINISHED" and r.experiment == "recommendation_demo"
        assert r.tags[TAG_BASELINE] == ("true" if model_dir == "baseline" else "false")
        assert r.params["model_id"] == model_id and r.params["catalog_size"] == str(len(catalog))
        assert r.params["catalog_digest"] == digest_json(catalog)
        for name in ("recall_at_10", "ndcg_at_10", "catalog_coverage"):
            assert 0.0 <= r.metrics[f"dev.{name}"] <= 1.0
        for name in ("recall_at_10", "ndcg_at_10"):
            low, high = r.metrics[f"dev.{name}.ci_low"], r.metrics[f"dev.{name}.ci_high"]
            assert low <= r.metrics[f"dev.{name}"] <= high
        assert r.metrics["resource.wall_seconds"] >= 0
        for split_name in ("train", "dev"):
            assert r.tags[f"factory.dataset.recommendation-features.{split_name}"] == digest_file(
                work / "features" / f"{split_name}.parquet"
            )
        art = Path(store.client.get_run(r.run_id).info.artifact_uri.removeprefix("file://")) / "model"
        for name, digest in doc["artifacts"].items():
            assert r.params[f"artifact.{name}"] == digest == digest_file(art / name)
        assert (art / "signature.json").is_file()
        pred = pq.read_table(work / "predictions" / model_dir / "dev.parquet")
        assert pred.column_names == ["row_id", "items", "scores", "fallback"]
        assert pred.schema.field("items").type == pa.list_(pa.string())
        assert pred.schema.field("scores").type == pa.list_(pa.float64())
        assert "relevant" not in pred.column_names and "StockCode" not in pred.column_names  # no truth
    assert len({r.run_id for r in runs.values()}) == 3

    # a cache hit is not a new training run: nothing re-runs and MLflow has the same three runs
    again = run(root, CASE)
    assert again["exit_code"] == 0 and again["ran"] == [], again
    for model_dir, r in runs.items():
        doc = json.loads((work / "model" / model_dir / "train.json").read_text())
        assert [x.run_id for x in store.find_runs(TAG_TRIAL, doc["trial_key"])] == [r.run_id]


# --------------------------------------------------------------------------- U04-S6


def test_frozen_candidate_loads_with_the_interface_schemas(trained: Trained, tmp_path: Path) -> None:
    from mlops_factory.serving.loader import load_predictor

    reqs = trained.requests[:12]
    for model_dir, fc in trained.frozen.items():
        model_id = MODELS[model_dir]
        check = verify_candidate(trained.paths, fc.digest, data=True)
        assert check.ok, check.problems
        man = fc.manifest
        bundle = object_dir(trained.paths.objects, bundle_object_digest(man))
        # the bundle's schemas are exactly interfaces/cases.py
        assert json.loads((bundle / "schema" / "input.json").read_text()) == input_schema(CASE)
        assert json.loads((bundle / "schema" / "output.json").read_text()) == output_schema(CASE)
        assert man.input_schema == digest_json(input_schema(CASE))
        assert man.output_schema == digest_json(output_schema(CASE))
        cfg = man.inference_config
        assert type(cfg["catalog_size"]) is int and isinstance(cfg["catalog_digest"], str)
        assert cfg["catalog_size"] == trained.docs[model_dir]["fit"]["catalog_size"]
        assert {a.path: a.loader for a in man.artifacts} == {
            "model/model.npz": "npz",
            "transform/preprocess.json": "json",
            "config/ranking.json": "json",
        }
        mv = trained.store.get_model_version(
            f"recommendation_demo-{model_id}", int(man.run.mlflow_model_version or 0)
        )
        assert mv.run_id == man.run.mlflow_run_id == trained.docs[model_dir]["mlflow_run_id"]

        pred = resolve_loader(CASE)(bundle, man)  # the loader serving and batch use
        assert isinstance(pred, Predictor)
        info = pred.info
        assert info.case == CASE and info.candidate == fc.digest and info.model_id == model_id
        assert info.model_version == mv.version and info.max_batch == MAX_BATCH
        assert (info.input_schema, info.output_schema) == (man.input_schema, man.output_schema)
        pred.warmup()
        out = pred.predict(reqs)
        declared = {f["name"]: f["dtype"] for f in output_schema(CASE)["fields"]}
        for o in out:
            assert list(o) == list(declared)  # exactly the declared fields
            assert type(o["items"]) is list and all(type(i) is str for i in o["items"])
            assert type(o["scores"]) is list and all(type(s) is float for s in o["scores"])
            assert len(o["items"]) == len(o["scores"]) and o["fallback"] in RECO_FALLBACKS
        json.dumps(out, allow_nan=False)
        served = load_predictor(trained.paths, fc.digest)
        assert served.warmed and served.predictor.info == info and served.predictor.predict(reqs) == out

        # a damaged copy of the bundle, or a manifest of another case, does not load
        broken = tmp_path / f"bundle-{model_dir}"
        shutil.copytree(bundle, broken)
        target = broken / "artifacts" / "model" / "model.npz"
        target.chmod(0o644)
        data = bytearray(target.read_bytes())
        data[len(data) // 2] ^= 0x01
        target.write_bytes(bytes(data))
        with pytest.raises(PredictorLoadError):
            resolve_loader(CASE)(broken, man)
        other = CandidateManifest.model_validate({**man.model_dump(), "case": "fraud_demo"})
        with pytest.raises(PredictorLoadError):
            resolve_loader(CASE)(bundle, other)


def test_invalid_requests_are_rejected(trained: Trained) -> None:
    pred = trained.predictors["item-cosine"]
    base = next(r for r in trained.requests if len(r["history"]) >= 2)
    as_of = base["as_of"]
    h0 = base["history"][0]
    later = dict(h0, invoice_date="2011-12-31T00:00:00.000000Z")

    def with_line(**change: Any) -> dict[str, Any]:
        return {**base, "history": [dict(h0, **change), *base["history"][1:]]}

    bad: dict[str, tuple[Any, str]] = {
        "history at as_of": (
            {**base, "history": [*base["history"], dict(h0, invoice_date=as_of)]},
            "history",
        ),
        "history after as_of": ({**base, "history": [*base["history"], later]}, "history"),
        "history too long": ({**base, "history": [h0] * (RECO_MAX_HISTORY_LINES + 1)}, "history"),
        "history out of order": ({**base, "history": list(reversed(base["history"]))}, "history"),
        "history not a list": ({**base, "history": "85123A"}, "history"),
        "history entry not an object": ({**base, "history": [["x"]]}, "history"),
        "history extra field": (with_line(Description=MARKER), "history"),
        "history missing field": (
            {**base, "history": [{k: v for k, v in h0.items() if k != "quantity"}]},
            "history",
        ),
        "quantity as text": (with_line(quantity="1"), "history"),
        "quantity as float": (with_line(quantity=1.0), "history"),
        "quantity as bool": (with_line(quantity=True), "history"),
        "price as text": (with_line(unit_price="1.0"), "history"),
        "price nan": (with_line(unit_price=float("nan")), "history"),
        "price bool": (with_line(unit_price=False), "history"),
        "date not utc": (with_line(invoice_date="2011-01-01 10:00:00"), "history"),
        "empty stock code": (with_line(stock_code=""), "history"),
        "invoice not text": (with_line(invoice_no=536365), "history"),
        "k zero": ({**base, "k": 0}, "k"),
        "k above max": ({**base, "k": RECO_MAX_K + 1}, "k"),
        "k bool": ({**base, "k": True}, "k"),
        "k float": ({**base, "k": 10.0}, "k"),
        "k text": ({**base, "k": "10"}, "k"),
        "k missing": ({k: v for k, v in base.items() if k != "k"}, "k"),
        "customer as int": ({**base, "customer_id": 12345}, "customer_id"),
        "customer empty": ({**base, "customer_id": ""}, "customer_id"),
        "customer too long": ({**base, "customer_id": MARKER + "x" * 64}, "customer_id"),
        "country as int": ({**base, "country": 7}, "country"),
        "as_of without zone": ({**base, "as_of": "2011-09-05T00:00:00"}, "as_of"),
        "as_of impossible date": ({**base, "as_of": "2011-02-30T00:00:00Z"}, "as_of"),
        "as_of null": ({**base, "as_of": None}, "as_of"),
        "extra field": ({**base, "row_id": "r1"}, "row_id"),
        "not an object": ("customer", "*"),
    }
    for name, (record, field) in bad.items():
        before = copy.deepcopy(record)
        with pytest.raises(InvalidInput) as exc:
            pred.predict([base, record])
        errors = exc.value.errors
        assert errors and {e["index"] for e in errors} == {1}, name
        assert field in {e["field"] for e in errors}, (name, errors)
        assert MARKER not in str(exc.value), name  # values are never echoed
        assert record == before, name  # the input is not mutated
    with pytest.raises(InvalidInput) as exc:
        pred.predict([base] * (MAX_BATCH + 1))
    assert exc.value.errors[0]["index"] == -1
    with pytest.raises(InvalidInput):
        pred.predict({"records": [base]})  # type: ignore[arg-type]

    # uncleaned but well-typed lines, null country, k bounds and a long history are accepted
    ok = [
        with_line(quantity=-5, unit_price=0.0),
        {**base, "country": None},
        {**base, "k": 1},
        {**base, "k": RECO_MAX_K},
        {**base, "history": [h0] * RECO_MAX_HISTORY_LINES},
        {**base, "customer_id": None, "history": []},
    ]
    outs = pred.predict(ok)
    assert [len(o["items"]) for o in outs] == [10, 10, 1, min(RECO_MAX_K, len(pred.catalog)), 10, 10]


# --------------------------------------------------------------------------- U04-S7


def test_predictor_on_built_requests_matches_dev_predictions(trained: Trained) -> None:
    train, dev = trained.split("train"), trained.split("dev")
    both = pd.concat([train, dev], ignore_index=True)
    truth = first_baskets(train, dev)
    assert trained.ids == sorted(truth)
    # R1/R2: each request holds every own line before as_of (uncleaned), ascending
    for sid, req in zip(trained.ids, trained.requests, strict=True):
        t = truth[sid]
        own = both[(both["CustomerID"] == t["customer"]) & (both["InvoiceDate"] < t["as_of"])]
        assert len(req["history"]) == len(own) and req["customer_id"] == t["customer"]
        keys = [(parse_time(x["invoice_date"]), x["invoice_no"]) for x in req["history"]]
        assert keys == sorted(keys)
    for model_dir, pred in trained.predictors.items():
        dev_pred = trained.dev_predictions(model_dir)
        assert list(dev_pred["row_id"]) == trained.ids
        outs: list[dict[str, Any]] = []
        for start in range(0, len(trained.requests), MAX_BATCH):
            outs += pred.predict(trained.requests[start : start + MAX_BATCH])
        for out, items, scores, fallback in zip(
            outs, dev_pred["items"], dev_pred["scores"], dev_pred["fallback"], strict=True
        ):
            assert out["items"] == list(items) and out["fallback"] == fallback, model_dir
            assert out["scores"] == list(scores), model_dir  # bit-identical floats
    # the R1 limit (most recent lines, before cleaning): vectorized dev histories = request histories
    limit = 4
    kept, _ = dt.clean(train)
    subjects = dt.dev_subjects(dev, set(kept["CustomerID"].astype(str)))
    cat = trained.predictors["baseline"].ranker.catalog
    hist = dt.subject_histories(train, dev, subjects, cat, limit=limit)
    assert hist.truncated_subjects > 0
    builder = RequestBuilder(both, limit=limit)
    for sid, cust, as_of in zip(
        subjects.ids, subjects.frame["customer"], subjects.frame["as_of"], strict=True
    ):
        req = builder.request(cust, as_of)
        assert len(req["history"]) <= limit
        lines = [
            (x["invoice_no"], parse_time(x["invoice_date"]), x["stock_code"], x["quantity"], x["unit_price"])
            for x in req["history"]
        ]
        idx, w, _ = history_input(lines, cat.index())
        want = hist.usable.get(sid, (np.zeros(0, dtype=np.int64), np.zeros(0)))
        assert np.array_equal(idx, want[0]) and np.array_equal(w, want[1]), sid


# --------------------------------------------------------------------------- U04-S9


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_ready(
    client: httpx.Client, proc: subprocess.Popen[bytes], timeout: float = 180.0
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


def test_online_records_and_batch_agree(trained: Trained, tmp_path: Path) -> None:
    root = tmp_path / "proj"
    shutil.copytree(trained.root, root, symlinks=True)
    paths = FactoryPaths(root)
    fc = trained.frozen["item-cosine"]
    local = trained.predictors["item-cosine"]
    picked = [*range(25), *range(len(trained.ids) - 5, len(trained.ids))]  # known and cold-start
    ids = [trained.ids[i] for i in picked]
    requests = [copy.deepcopy(trained.requests[i]) for i in picked]
    # a cancellation line with a marker invoice number: data for the model, never stored anywhere
    j = next(i for i, r in enumerate(requests) if r["history"])
    first = requests[j]["history"][0]
    requests[j]["history"].insert(0, line(f"C{MARKER}", first["invoice_date"], first["stock_code"], qty=-1))
    requests[j]["history"].sort(key=lambda x: (parse_time(x["invoice_date"]), x["invoice_no"]))
    ids.append("anon-1")
    requests.append({**requests[j], "customer_id": None, "history": []})
    expected = local.predict(requests)
    assert {o["fallback"] for o in expected} == {"none", "no_usable_history", "unknown_customer"}

    port = _free_port()
    log = tmp_path / "worker.log"
    cmd = [
        sys.executable,
        "-m",
        "mlops_factory.serving.worker",
        "--candidate",
        fc.digest,
        "--port",
        str(port),
    ]
    with log.open("wb") as fh:
        proc = subprocess.Popen(
            cmd, stdout=fh, stderr=subprocess.STDOUT, env={**os.environ, "FACTORY_PROJECT_ROOT": str(root)}
        )
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=120.0) as client:
            ready = _wait_ready(client, proc)
            assert ready["candidate"] == fc.digest and ready["case"] == CASE
            r = client.post("/v1/predict", json={"records": requests}, headers={"Idempotency-Key": "u04-s9"})
            assert r.status_code == 200, r.text
            online = r.json()
            assert online["predictions"] == expected  # same Predictor: identical lists and floats
            rejected = client.post("/v1/predict", json={"records": [{**requests[0], "k": 0}]})
            assert rejected.status_code == 422 and rejected.json()["errors"][0]["field"] == "k"
    finally:
        proc.terminate()
        try:
            code = proc.wait(30)
        except subprocess.TimeoutExpired:
            proc.kill()
            code = proc.wait(10)
    assert code == 0, log.read_text()[-2000:]

    # S02: the request and one event per record are durable, with the list outputs as returned
    conn = sqlite3.connect(paths.control_db)
    conn.row_factory = sqlite3.Row
    try:
        req = dict(
            conn.execute("SELECT * FROM prediction_requests WHERE idempotency_key='u04-s9'").fetchone()
        )
        events = [
            json.loads(x["event_json"])
            for x in conn.execute(
                "SELECT event_json FROM prediction_events WHERE idempotency_key='u04-s9' ORDER BY seq"
            )
        ]
        db_text = "\n".join(
            json.dumps(dict(x), default=str)
            for table in ("prediction_requests", "prediction_events")
            for x in conn.execute(f"SELECT * FROM {table}")
        )
    finally:
        conn.close()
    assert req["state"] == "ok" and req["candidate"] == fc.digest
    assert [e["output"] for e in events] == expected
    assert all(e["case"] == CASE and e["status"] == "ok" for e in events)
    assert all(set(e["feature_summary"]) <= {"k"} for e in events)  # histories are never summarised
    assert MARKER not in db_text and MARKER not in log.read_text()

    # S03: the batch job over the same requests stores the same lists, chunked differently
    inp = tmp_path / "in" / "requests.parquet"
    inp.parent.mkdir(parents=True)
    pq.write_table(requests_table(ids, requests), inp)
    result = run_batch(paths, BatchRequest(case=CASE, candidate=fc.digest, input_path=inp, chunk_rows=7))
    assert result.state == "completed" and result.failed_rows == 0 and result.output_manifest is not None
    man = json.loads(result.output_manifest.read_text())
    table = pq.read_table(result.output_manifest.parent / man["output_file"])
    assert table.schema.field("items").type == pa.list_(pa.string())
    assert table.schema.field("scores").type == pa.list_(pa.float64())
    rows = table.to_pylist()
    assert [x.pop("row_id") for x in rows] == ids
    assert rows == online["predictions"]
    assert man["candidate"] == online["candidate"] == fc.digest
    assert man["model_version"] == online["model_version"] == ready["model_version"]
    assert MARKER not in result.output_manifest.read_text()

    # the same validation decides in batch: the request the server rejected is a failed row
    one = requests_table(["bad-1"], [{**requests[0], "k": 0}])
    bad_inp = tmp_path / "in" / "bad.parquet"
    pq.write_table(one, bad_inp)
    failed = run_batch(paths, BatchRequest(case=CASE, candidate=fc.digest, input_path=bad_inp))
    assert (
        failed.state == "tolerance_exceeded"
        and failed.failed_rows == 1
        and failed.failed_manifest is not None
    )
    entries = json.loads(failed.failed_manifest.read_text())["entries"]
    assert [e["row_id"] for e in entries] == ["bad-1"] and entries[0]["errors"][0]["field"] == "k"


# --------------------------------------------------------------------------- U04-S10


def test_smoke_recommendation_runs_end_to_end(tmp_path: Path) -> None:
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
    subjects = 30 + len(reco_project.COLD_START)  # every fixture customer has a dev basket
    for model in report["models"].values():
        assert model["candidate"].startswith("sha256:") and isinstance(model["model_version"], int)
        assert model["predicted"] == subjects and model["catalog_size"] == 40
        assert model["fallbacks"] == {"none": 30, "no_usable_history": len(reco_project.COLD_START)}
    assert list(tmp_path.iterdir()) == []  # the temporary project was removed


# --------------------------------------------------------------------------- review regressions (U04)


def _copy_project(trained: Trained, tmp_path: Path) -> Path:
    root = tmp_path / "proj"
    shutil.copytree(trained.root, root, symlinks=True)
    return root


def test_split_manifest_change_is_a_new_trial_not_a_conflict(trained: Trained, tmp_path: Path) -> None:
    """Review 1A: the split manifest train reads (D02 exclusions) is a stage dependency and part of
    the trial key, so a new manifest over the same split files is a new trial."""
    root = _copy_project(trained, tmp_path)
    deps = stage_deps(root, CASE)["train"]["deps"]
    manifest = root / ".factory/data/manifests/recommendation_demo-split.manifest.json"
    assert {
        ".factory/data/manifests/recommendation_demo-split.manifest.json",
        ".factory/work/recommendation_demo/split.json",
    } <= set(deps)
    raw = json.loads(manifest.read_text())
    old = next(e["count"] for e in raw["exclusions"] if e["reason"] == "cancelled_invoice_lines")
    for e in raw["exclusions"]:
        if e["reason"] == "cancelled_invoice_lines":
            e["count"] += 1  # a new D02 run with one more excluded line: same split files
    manifest.write_text(json.dumps(raw, indent=1))
    store = reco_project.local_store(root)
    w, p = reco_project.work(root), reco_project.params(root)
    docs = rp.train(root, w, p, tracking=store)  # what the train stage runs once the manifest changed
    rp.predict_dev(root, w, p)
    for model_dir, doc in docs.items():
        before = trained.docs[model_dir]
        assert doc["trial_key"] != before["trial_key"] and doc["mlflow_run_id"] != before["mlflow_run_id"]
        assert not doc["mlflow_run_reused"]
        assert doc["inputs"]["split_manifest"] == digest_json(raw)
        run_params = store.get_run(doc["mlflow_run_id"]).params
        assert run_params["cleaning.d02.cancelled_invoice_lines"] == str(old + 1)
        assert doc["artifacts"] == before["artifacts"]  # the model itself is the same
    fc = freeze_candidate(
        root, "item-cosine", store, request_id="req-u04-r1", budget_reservation_id="res-u04-r1"
    )
    assert fc.manifest.run.mlflow_run_id == docs["item-cosine"]["mlflow_run_id"]

    # split files that no longer match the manifest are refused before anything is fitted
    for f in raw["files"]:
        if f["path"].endswith("/train.parquet"):
            f["digest"] = "sha256:" + "0" * 64
    manifest.write_text(json.dumps(raw, indent=1))
    with pytest.raises(rp.TrainError, match="do not match the split manifest"):
        rp.train(root, w, p, tracking=store)


def test_shared_code_change_is_a_new_trial_not_a_conflict(
    trained: Trained, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review 1B: the G01 metric/bootstrap code behind the logged dev CIs (and the case interface,
    canonical digests) are train dependencies and part of the code digest."""
    from mlops_factory.cases.recommendation_demo import SHARED_CODE
    from mlops_factory.tracking.mlflow_adapter import TrackingConflict

    root = _copy_project(trained, tmp_path)
    deps = stage_deps(root, CASE)
    for stage in ("train", "predict_dev"):
        assert set(SHARED_CODE[stage]) <= set(deps[stage]["deps"])
        assert all((root / rel).is_file() for rel in SHARED_CODE[stage])
    assert "src/mlops_factory/evaluation/bootstrap.py" in SHARED_CODE["train"]
    store = reco_project.local_store(root)
    w, p = reco_project.work(root), reco_project.params(root)
    original = bs.rng_for
    monkeypatch.setattr(bs, "rng_for", lambda seed, label="": original(seed + 1, label))
    # control: other CI values under an unchanged code digest are refused, never overwritten
    with pytest.raises(TrackingConflict):
        rp.train(root, w, p, tracking=store)
    # the same behaviour change made in bootstrap.py is a new code digest, so a new trial
    target = root / "src/mlops_factory/evaluation/bootstrap.py"
    target.write_text(target.read_text() + "\n# changed stream (test)\n")
    assert rp.code_digest(root) != trained.docs["baseline"]["code_digest"]
    docs = rp.train(root, w, p, tracking=store)
    for model_dir, doc in docs.items():
        before = trained.docs[model_dir]
        assert doc["trial_key"] != before["trial_key"] and not doc["mlflow_run_reused"]
        assert (
            store.get_run(doc["mlflow_run_id"]).metrics["dev.recall_at_10.ci_low"]
            == doc["dev_metrics"]["recall_at_10"]["ci_low"]
        )
        assert doc["dev_metrics"]["recall_at_10"]["value"] == before["dev_metrics"]["recall_at_10"]["value"]


def test_train_params_are_validated(trained: Trained) -> None:
    """Review 6: params that the code cannot honour are refused before anything is read or fitted."""
    good = reco_project.params(trained.root)["train"]
    assert rp.check_params(good)["k"] == 10
    bad = {
        "k zero": {**good, "k": 0},
        "k above max": {**good, "k": RECO_MAX_K + 1},
        "k bool": {**good, "k": True},
        "k float": {**good, "k": 10.0},
        "seed missing": {k: v for k, v in good.items() if k != "seed"},
        "neighbors zero": {**good, "item_cosine": {"neighbors": 0}},
        "components zero": {**good, "svd": {"n_components": 0, "n_iter": 7}},
        "subset zero": {**good, "customer_subset": {**good["customer_subset"], "max_customers": 0}},
        "subset method": {**good, "customer_subset": {**good["customer_subset"], "method": "random"}},
        "repeat weight": {**good, "repeat_weight": "binary"},
    }
    for tp in bad.values():
        with pytest.raises(rp.TrainError):
            rp.check_params(tp)
        with pytest.raises(rp.TrainError):  # the stage refuses them before touching any file
            rp.train(
                trained.root, Path("/nonexistent-work"), {**reco_project.params(trained.root), "train": tp}
            )


def test_ranking_invariants_fail_loudly(trained: Trained, monkeypatch: pytest.MonkeyPatch) -> None:
    """Review 3: batch stores types only, so the Predictor checks the declared output constraints
    (distinct catalog items, lengths, order, fallback values) before returning anything."""
    from mlops_factory.cases.recommendation_demo.models import Ranker, RankingInvariantError, check_ranking

    catalog = frozenset(trained.predictors["baseline"].catalog)
    a, b = sorted(catalog)[:2]
    good = {"items": [a, b], "scores": [0.5, 0.25], "fallback": "none"}
    check_ranking(good, k=2, catalog=catalog)
    broken = {
        "duplicate": {**good, "items": [a, a]},
        "outside catalog": {**good, "items": [a, "99999-NEW"]},
        "too short": {**good, "items": [a], "scores": [0.5]},
        "length mismatch": {**good, "scores": [0.5]},
        "increasing": {**good, "scores": [0.25, 0.5]},
        "nan": {**good, "scores": [float("nan"), 0.25]},
        "int score": {**good, "scores": [1, 0.25]},
        "fallback": {**good, "fallback": "guess"},
        "extra field": {**good, "rank": [1, 2]},
    }
    for out in broken.values():
        with pytest.raises(RankingInvariantError):
            check_ranking(out, k=2, catalog=catalog)
    paths = trained.paths
    fresh = load_frozen(paths, trained.frozen["item-cosine"].digest)
    known = next(r for r in trained.requests if r["history"])
    anon = {**known, "customer_id": None, "history": []}
    # a corrupted fallback order or non-finite personal scores never leave the Predictor
    order = fresh.ranker._pop_order.copy()
    object.__setattr__(fresh.ranker, "_pop_order", np.zeros_like(order))
    with pytest.raises(RankingInvariantError):
        fresh.predict([anon])
    object.__setattr__(fresh.ranker, "_pop_order", order)
    assert fresh.predict([anon]) == trained.predictors["item-cosine"].predict([anon])
    monkeypatch.setattr(Ranker, "personal_scores", lambda self, idx, w: np.full(self.catalog.size, np.nan))
    with pytest.raises(RankingInvariantError):
        fresh.predict([known])


def test_frozen_transform_names_every_predictor_module(
    trained: Trained, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review 4: the candidate's transform code digest covers every module the Predictor runs, and
    the Predictor refuses to load under other code."""
    import ast
    import importlib.util

    from mlops_factory.cases.recommendation_demo import predictor as pmod

    files = pmod.predictor_code_files()
    for model_dir, fc in trained.frozen.items():
        (ref,) = [t for t in fc.manifest.transforms if t.name == pmod.TRANSFORM_NAME]
        assert ref.code_digest == pmod.predictor_code_digest() == pmod.code_digest_of(files), model_dir
    # every mlops_factory module imported by those modules is digested or is types/errors only
    allowed = set(pmod.PREDICTOR_MODULES) | set(pmod.TYPE_ONLY_MODULES)
    for name, path in files.items():
        for node in ast.walk(ast.parse(path.read_text())):
            targets: list[str] = []
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("mlops_factory"):
                for alias in node.names:
                    sub = f"{node.module}.{alias.name}"
                    package = hasattr(importlib.import_module(node.module), "__path__")
                    targets.append(
                        sub if package and importlib.util.find_spec(sub) is not None else node.module
                    )
            elif isinstance(node, ast.Import):
                targets += [a.name for a in node.names if a.name.startswith("mlops_factory")]
            for t in targets:
                assert t in allowed, f"{name} imports {t}, which is neither digested nor type-only"
    assert {
        "mlops_factory.cases.recommendation_demo.data",
        "mlops_factory.cases.recommendation_demo.artifacts",
    } <= set(files)
    # a change to data.py alone changes the digest
    changed = dict(files)
    copy_of_data = tmp_path / "data_copy.py"
    copy_of_data.write_text(
        files["mlops_factory.cases.recommendation_demo.data"].read_text() + "\n# changed\n"
    )
    changed["mlops_factory.cases.recommendation_demo.data"] = copy_of_data
    assert pmod.code_digest_of(changed) != pmod.predictor_code_digest()
    # a candidate frozen under other predictor code is refused (freeze it again instead)
    man = trained.frozen["svd-32"].manifest
    bundle = object_dir(trained.paths.objects, bundle_object_digest(man))
    monkeypatch.setattr(pmod, "predictor_code_digest", lambda: "sha256:" + "0" * 64)
    with pytest.raises(PredictorLoadError, match="changed since this candidate was frozen"):
        resolve_loader(CASE)(bundle, man)


def test_history_must_be_a_list_with_a_customer(trained: Trained) -> None:
    """Review 5: `history` is a JSON list, and a non-empty history needs a customer id (rule R3
    sends an unknown customer with an empty history; the builder never does otherwise)."""
    pred = trained.predictors["baseline"]
    known = next(r for r in trained.requests if r["history"])
    for record in ({**known, "history": tuple(known["history"])}, {**known, "customer_id": None}):
        with pytest.raises(InvalidInput) as exc:
            pred.predict([known, record])
        assert {(e["index"], e["field"]) for e in exc.value.errors} == {(1, "history")}
    out = pred.predict([{**known, "customer_id": None, "history": []}])
    assert out[0]["fallback"] == "unknown_customer"
    builder = RequestBuilder(pd.concat([trained.split("train"), trained.split("dev")], ignore_index=True))
    assert builder.request(None, pd.Timestamp("2011-12-01", tz="UTC"))["history"] == []
