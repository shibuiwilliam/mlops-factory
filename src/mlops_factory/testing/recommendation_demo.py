"""Temporary recommendation projects for tests and `make smoke CASE=recommendation` (U04).

The lines are the synthetic Online Retail look-alike of `testing.fixtures.recommendation`
(structure checks only, never performance evidence), stretched over the contract's cutoffs and
extended with a few deterministic lines the scenarios need: dev customers without train history
(cold start), items first sold in dev (future-only), a known customer whose first dev basket holds
a future-only item, and uncleaned train lines (zero price, non-positive quantity) next to the
fixture's cancellations, non-product codes and missing customer ids. The table is written as the
`online-retail` xlsx and split by the real D02 code (`data.build.build_case`); MLflow runs go to a
local SQLite file.
"""

from __future__ import annotations

import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from mlops_factory.canonical import digest_file
from mlops_factory.contracts.manifests import DataManifest, FileEntry, SourceRef
from mlops_factory.data.build import build_case
from mlops_factory.paths import FactoryPaths
from mlops_factory.pipelines import stage
from mlops_factory.pipelines.runner import render
from mlops_factory.testing import fixtures
from mlops_factory.tracking.mlflow_adapter import MlflowTracking

ROOT = Path(__file__).resolve().parents[3]  # repository root (src layout)
CASE = "recommendation_demo"
ASSET = "online-retail"
XLSX = "extracted/Online Retail.xlsx"
N_INVOICES = 1440  # 6 h apart from 2010-12-01: train, dev and acceptance periods are all populated
PKG = "src/mlops_factory/cases/recommendation_demo"
GENERIC = (
    "pyproject.toml",
    "uv.lock",
    "src/mlops_factory/pipelines/stage.py",
    "src/mlops_factory/data/validate.py",
)
COLD_START = tuple(f"{13001 + i}" for i in range(10))
FUTURE_ONLY = ("90001", "90002", "90003", "90004")
KNOWN_WITH_FUTURE_ITEM = "12001"


def _line(
    inv: str, code: str, qty: int, when: str, price: float, cust: str | None, country: str
) -> dict[str, Any]:
    return {
        "InvoiceNo": inv,
        "StockCode": code,
        "Description": f"ITEM {code}",
        "Quantity": qty,
        "InvoiceDate": pd.Timestamp(when),
        "UnitPrice": price,
        "CustomerID": cust,
        "Country": country,
    }


def fixture_lines(invoices: int = N_INVOICES, seed: int = fixtures.SEED) -> pd.DataFrame:
    """The raw (uncleaned) invoice lines of the test asset, in file order."""
    base = fixtures.recommendation(invoices=invoices, seed=seed)
    extra: list[dict[str, Any]] = []
    # cold-start customers: first basket in dev, with catalog items and some future-only items
    for i, cust in enumerate(COLD_START):
        day = pd.Timestamp("2011-09-03 09:00") + pd.Timedelta(days=4 * i)
        inv = f"6{70000 + i}"
        codes = [f"{20000 + (3 * i) % 40}", f"{20000 + (3 * i + 7) % 40}"]
        if i % 2 == 0:
            codes.append(FUTURE_ONLY[i % 3])
        extra += [_line(inv, c, 1 + j, str(day), 1.25, cust, "United Kingdom") for j, c in enumerate(codes)]
        if i < 4:  # a later dev basket and an acceptance basket (never the evaluated first one)
            later = day + pd.Timedelta(days=2, hours=3)
            extra.append(_line(f"6{71000 + i}", f"{20000 + i}", 2, str(later), 2.5, cust, "France"))
            extra.append(_line(f"6{72000 + i}", f"{20010 + i}", 2, "2011-11-15 10:00", 2.5, cust, "France"))
    # a known customer whose first dev basket holds a future-only item
    extra += [
        _line("669990", "20005", 3, "2011-09-01 00:10", 0.85, KNOWN_WITH_FUTURE_ITEM, "United Kingdom"),
        _line(
            "669990", FUTURE_ONLY[3], 1, "2011-09-01 00:10", 4.95, KNOWN_WITH_FUTURE_ITEM, "United Kingdom"
        ),
    ]
    # uncleaned train lines the D02 split and the model's policy exclude
    extra += [
        _line("669991", "20011", 2, "2011-03-02 11:00", 0.0, "12002", "United Kingdom"),  # zero price
        _line("669992", "20012", 0, "2011-03-03 11:00", 1.5, "12003", "United Kingdom"),  # zero quantity
        _line("669993", "20013", -2, "2011-03-04 11:00", 1.5, "12004", "United Kingdom"),  # negative, not C
    ]
    return pd.concat([base, pd.DataFrame(extra)], ignore_index=True)


def write_asset(root: Path, lines: pd.DataFrame, *, seed: int = fixtures.SEED) -> Path:
    paths = FactoryPaths(root).ensure()
    xlsx = paths.raw / ASSET / XLSX
    xlsx.parent.mkdir(parents=True, exist_ok=True)
    lines.to_excel(xlsx, index=False, engine="openpyxl")
    man = DataManifest(
        schema_version="factory.manifest.data/v1",
        asset_id=ASSET,
        kind="fixture",
        case=CASE,
        source=SourceRef(
            url="fixture://mlops_factory.testing.recommendation_demo.fixture_lines",
            license="generated test data (this project)",
            publisher="mlops-factory",
            generator=f"fixtures.recommendation/invoices={N_INVOICES}/seed={seed}+u04-extra",
        ),
        files=[FileEntry(path=XLSX, digest=digest_file(xlsx), bytes=xlsx.stat().st_size)],
        created_at=datetime(2026, 11, 15, tzinfo=UTC),
    )
    (paths.data / "manifests").mkdir(parents=True, exist_ok=True)
    (paths.data / "manifests" / f"{ASSET}.manifest.json").write_text(man.model_dump_json(indent=1))
    return xlsx


def make_project(base: Path, *, seed: int = fixtures.SEED, lines: pd.DataFrame | None = None) -> Path:
    """A project root with the fixture lines as the `online-retail` asset and its D02 split."""
    root = base / "proj"
    from mlops_factory.cases.recommendation_demo import SHARED_CODE

    shared = sorted({rel for rels in SHARED_CODE.values() for rel in rels})  # code deps of the stages
    package = sorted(str(p.relative_to(ROOT)) for p in (ROOT / PKG).glob("*.py"))
    for rel in (*GENERIC, *package, *shared):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / rel, root / rel)
    shutil.copytree(ROOT / "contracts" / "cases" / CASE, root / "contracts" / "cases" / CASE)
    write_asset(root, fixture_lines(seed=seed) if lines is None else lines, seed=seed)
    build_case(root, CASE)
    render(root, CASE)
    return root


def params(root: Path) -> dict[str, Any]:
    return stage._params(root, CASE)


def work(root: Path) -> Path:
    return FactoryPaths(root).work / CASE


def stage_inputs(root: Path) -> None:
    """validate -> split -> features, in-process (the same functions the pipeline stages run)."""
    w, p = work(root), params(root)
    w.mkdir(parents=True, exist_ok=True)
    for name in ("validate", "split", "features"):
        getattr(stage, f"stage_{name}")(root, CASE, w, p)


def local_store(root: Path) -> MlflowTracking:
    return MlflowTracking.local(FactoryPaths(root).mlflow)


def train(root: Path, store: MlflowTracking) -> dict[str, dict[str, Any]]:
    from mlops_factory.cases.recommendation_demo import pipeline as rp

    out: dict[str, dict[str, Any]] = rp.train(root, work(root), params(root), tracking=store)
    rp.predict_dev(root, work(root), params(root))
    return out


def split_lines(root: Path, split: str) -> pd.DataFrame:
    """A D02 split file's line columns (the free-text Description is not read)."""
    from mlops_factory.cases.recommendation_demo import data as dt

    path = FactoryPaths(root).data / "splits" / CASE / f"{split}.parquet"
    return dt.check_lines(pd.read_parquet(path, columns=list(dt.LINE_COLUMNS)), split)


def dev_requests(root: Path, *, k: int = 10) -> tuple[list[str], list[dict[str, Any]]]:
    """(subject ids, requests) of the dev subjects, built by the agent-side builder (R1–R3)."""
    from mlops_factory.cases.recommendation_demo import data as dt
    from mlops_factory.cases.recommendation_demo.requests import RequestBuilder

    train_lines, dev_lines = split_lines(root, "train"), split_lines(root, "dev")
    kept, _ = dt.clean(train_lines)
    subjects = dt.dev_subjects(dev_lines, set(kept["CustomerID"].astype(str)))
    builder = RequestBuilder(pd.concat([train_lines, dev_lines], ignore_index=True))
    reqs = [
        builder.request(c, t, k)
        for c, t in zip(subjects.frame["customer"], subjects.frame["as_of"], strict=True)
    ]
    return subjects.ids, reqs


def run_smoke(base: Path) -> dict[str, Any]:
    """`make smoke CASE=recommendation`: fixture project -> validate/split/features -> train the three
    models -> dev predictions -> freeze -> verified load through the serving loader -> predict the
    dev requests built by R1–R3 and compare with the dev prediction files. Structure check only:
    the numbers come from synthetic data and are never performance evidence."""
    from mlops_factory.cases.recommendation_demo import MODELS
    from mlops_factory.cases.recommendation_demo.candidate import freeze_candidate
    from mlops_factory.serving.loader import load_predictor

    root = make_project(base)
    stage_inputs(root)
    store = local_store(root)
    docs = train(root, store)
    paths = FactoryPaths(root)
    ids, requests = dev_requests(root)
    out: dict[str, Any] = {"case": CASE, "data": "synthetic fixture (not performance evidence)", "models": {}}
    for model in MODELS:
        fc = freeze_candidate(root, model, store, request_id="req-smoke", budget_reservation_id="res-smoke")
        loaded = load_predictor(paths, fc.digest)
        preds = loaded.predictor.predict(requests)
        dev = pd.read_parquet(work(root) / "predictions" / model / "dev.parquet")
        expected = {r: list(items) for r, items in zip(dev["row_id"], dev["items"], strict=True)}
        if [p["items"] for p in preds] != [expected[s] for s in ids]:
            raise RuntimeError(f"{model}: online rankings differ from the dev prediction file")
        out["models"][model] = {
            "mlflow_run_id": docs[model]["mlflow_run_id"],
            "candidate": fc.digest,
            "model_version": fc.manifest.run.mlflow_model_version,
            "catalog_size": fc.manifest.inference_config["catalog_size"],
            "predicted": len(preds),
            "fallbacks": {
                f: sum(1 for p in preds if p["fallback"] == f) for f in ("none", "no_usable_history")
            },
        }
    return out
