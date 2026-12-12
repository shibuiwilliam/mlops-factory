"""Temporary fraud projects for tests and `make smoke CASE=fraud` (U02).

The data comes from this project's own generator (`data/fraud_generator.py`, fraud-gen/1.0.0) with
*fixture* parameters (`FIXTURE`: fewer customers and days, more fraud events, so a small dev split
still has enough positives). The generator code is unchanged; the real asset keeps its frozen `lite`
parameters. Fixture numbers are structure checks only, never performance evidence. Runs are recorded
to a local MLflow SQLite file.

Replays (U02-S3) transform the generated transactions and label events before the D02 split is
built, keeping the label metadata consistent with the events (`label_available_at` = first
observation, `label_never_arrives` when there is none):
- `with_label_delay`: every label is disclosed `days` after its transaction (corrections 7 days later);
- `with_terminal_compromise`: every transaction of one terminal in a 14-day window is fraud;
- `with_rare_dev_positives`: only `keep` fraud labels remain in the dev period;
- `with_selective_review`: labels exist only for reviewed transactions (the amount rule's top share).
"""

from __future__ import annotations

import io
import shutil
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mlops_factory.canonical import digest_bytes
from mlops_factory.cases.fraud_demo import SHARED_CODE
from mlops_factory.contracts.manifests import DataManifest, FileEntry, SourceRef
from mlops_factory.data import fraud_generator as fg
from mlops_factory.data.build import build_case
from mlops_factory.paths import FactoryPaths
from mlops_factory.pipelines import stage
from mlops_factory.pipelines.runner import case_params, render
from mlops_factory.tracking.mlflow_adapter import MlflowTracking

ROOT = Path(__file__).resolve().parents[3]  # repository root (src layout)
CASE = "fraud_demo"
ASSET = "fraud-transactions-v1-lite"
PKG = "src/mlops_factory/cases/fraud_demo"
GENERIC = (
    "pyproject.toml",
    "uv.lock",
    "src/mlops_factory/pipelines/stage.py",
    "src/mlops_factory/data/validate.py",
    *SHARED_CODE,  # shared code the stages depend on (their code deps must exist in the project)
)
FIXTURE = replace(
    fg.PROFILES["lite"],
    n_customers=40,
    n_days=60,
    tx_per_day_high=5.0,
    terminal_compromises_per_day=0.2,
    takeovers_per_day=0.5,
    card_tests_per_day=0.4,
)
Transform = Callable[[pd.DataFrame, pd.DataFrame], tuple[pd.DataFrame, pd.DataFrame]]


def generate(params: fg.FraudParams = FIXTURE) -> tuple[pd.DataFrame, pd.DataFrame]:
    return fg.generate(params)


def _csv(df: pd.DataFrame) -> bytes:  # the same format as `data.materialize` writes
    buf = io.StringIO()
    df.to_csv(buf, index=False, lineterminator="\n", date_format="%Y-%m-%dT%H:%M:%S.%fZ")
    return buf.getvalue().encode()


def make_project(
    base: Path,
    *,
    params: fg.FraudParams = FIXTURE,
    transform: Transform | None = None,
    name: str = "proj",
    boosters: bool = False,
) -> Path:
    """A project root with generated transactions as the `fraud-transactions-v1-lite` asset (fixture
    parameters, optionally transformed by a replay) and its D02 split."""
    root = base / name
    for rel in (*GENERIC, *sorted(str(p.relative_to(ROOT)) for p in (ROOT / PKG).glob("*.py"))):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / rel, root / rel)
    shutil.copytree(ROOT / "contracts" / "cases" / CASE, root / "contracts" / "cases" / CASE)
    paths = FactoryPaths(root).ensure()
    tx, labels = generate(params)
    if transform is not None:
        tx, labels = transform(tx, labels)
    raw = paths.raw / ASSET
    raw.mkdir(parents=True)
    entries = []
    for fname, df in (("transactions.csv", tx), ("label_events.csv", labels)):
        data = _csv(df)
        (raw / fname).write_bytes(data)
        entries.append(FileEntry(path=fname, digest=digest_bytes(data), bytes=len(data)))
    man = DataManifest(
        schema_version="factory.manifest.data/v1",
        asset_id=ASSET,
        kind="fixture",
        case=CASE,
        source=SourceRef(
            url="fixture://mlops_factory.testing.fraud_demo",
            license="generated test data (this project)",
            publisher="mlops-factory",
            generator=f"{fg.GENERATOR_VERSION}/fixture/seed={params.seed}"
            + (f"/{getattr(transform, '__name__', 'replay')}" if transform else ""),
        ),
        files=entries,
        row_id="transaction_id",
        row_count=len(tx),
        created_at=datetime(2026, 11, 15, tzinfo=UTC),
    )
    (paths.data / "manifests").mkdir(parents=True, exist_ok=True)
    (paths.data / "manifests" / f"{ASSET}.manifest.json").write_text(man.model_dump_json(indent=1))
    build_case(root, CASE)
    render(root, CASE, case_params(CASE) if boosters else core_params())
    return root


def core_params() -> dict[str, Any]:
    """The committed fraud params without the booster sections (M02: in-process tests stay booster-free)."""
    p = case_params(CASE)
    for name in ("xgboost", "lightgbm"):
        p["train"].pop(name, None)
    return p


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


def train(
    root: Path, store: MlflowTracking, overrides: dict[str, Any] | None = None
) -> dict[str, dict[str, Any]]:
    """train + predict_dev in-process; `overrides` replace keys of `params["train"]`."""
    from mlops_factory.cases.fraud_demo import pipeline as fp

    p = params(root)
    if overrides:
        p = {**p, "train": {**p["train"], **overrides}}
    out: dict[str, dict[str, Any]] = fp.train(root, work(root), p, tracking=store)
    fp.predict_dev(root, work(root), p)
    return out


def history(root: Path) -> Any:
    """The known train+dev history of a staged project (`features.History`, train rows first)."""
    from mlops_factory.cases.fraud_demo import pipeline as fp

    return fp.load_inputs(work(root))


def dev_requests(root: Path, rows: np.ndarray | None = None) -> tuple[list[str], list[dict[str, Any]]]:
    """(row ids, requests) of dev rows built by the agent-side builder (all dev rows by default)."""
    from mlops_factory.cases.fraud_demo.requests import Builder

    inputs = history(root)
    idx = inputs.dev_idx if rows is None else inputs.dev_idx[np.asarray(rows, dtype=np.int64)]
    builder = Builder(inputs.history)
    return [str(inputs.history.row_id[i]) for i in idx], builder.requests(idx)


# --------------------------------------------------------------------------- replays (U02-S3)


def _sync_label_meta(tx: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """`label_available_at` = the first observation of each transaction's label; none -> never arrives."""
    first = labels.sort_values(["transaction_id", "version"]).groupby("transaction_id")["observed_at"].first()
    out = tx.copy()
    out["label_available_at"] = out["transaction_id"].map(first)
    out["label_never_arrives"] = out["label_available_at"].isna()
    return out


def with_label_delay(days: int) -> Transform:
    def delay(tx: pd.DataFrame, labels: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        t = labels["transaction_id"].map(tx.set_index("transaction_id")["tx_time"])
        out = labels.copy()
        extra = pd.to_timedelta((out["version"] - 1) * 7, unit="D")
        out["observed_at"] = t + pd.Timedelta(days=days) + extra
        return _sync_label_meta(tx, out), out

    delay.__name__ = f"label_delay_{days}d"
    return delay


def with_terminal_compromise(terminal: str, start: pd.Timestamp, days: int = 14) -> Transform:
    def compromise(tx: pd.DataFrame, labels: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        hit = (
            (tx["terminal_id"] == terminal)
            & (tx["tx_time"] >= start)
            & (tx["tx_time"] < start + pd.Timedelta(days=days))
        )
        out = tx.copy()
        out.loc[hit, "is_fraud"] = 1
        out.loc[hit, "fraud_scenario"] = "terminal_compromise"
        ids = set(out.loc[hit, "transaction_id"])
        ev = labels.copy()
        ev.loc[ev["transaction_id"].isin(ids), "label"] = 1
        return out, ev

    compromise.__name__ = f"terminal_compromise_{terminal}"
    return compromise


def with_rare_dev_positives(dev_start: pd.Timestamp, dev_end: pd.Timestamp, keep: int) -> Transform:
    def rare(tx: pd.DataFrame, labels: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        in_dev = (tx["tx_time"] >= dev_start) & (tx["tx_time"] < dev_end)
        labelled = tx["transaction_id"].isin(set(labels["transaction_id"]))
        frauds = tx.index[in_dev & (tx["is_fraud"] == 1)]
        kept = [i for i in frauds if labelled[i]][:keep]  # the kept positives do have label events
        drop = set(tx.loc[[i for i in frauds if i not in set(kept)], "transaction_id"])
        out = tx.copy()
        out.loc[out["transaction_id"].isin(drop), ["is_fraud", "fraud_scenario"]] = [0, "none"]
        ev = labels.copy()
        ev.loc[ev["transaction_id"].isin(drop), "label"] = 0
        return out, ev

    rare.__name__ = f"rare_dev_positives_{keep}"
    return rare


def with_selective_review(share: float) -> Transform:
    """Only the `share` of transactions with the largest amounts is reviewed (and labelled)."""

    def selective(tx: pd.DataFrame, labels: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        cut = float(np.quantile(tx["amount"], 1.0 - share))
        reviewed = set(tx.loc[tx["amount"] >= cut, "transaction_id"])
        ev = labels[labels["transaction_id"].isin(reviewed)].reset_index(drop=True)
        return _sync_label_meta(tx, ev), ev

    selective.__name__ = f"selective_review_{share}"
    return selective


# --------------------------------------------------------------------------- smoke


def run_smoke(base: Path) -> dict[str, Any]:
    """`make smoke CASE=fraud`: fixture project → validate/split/features → train the three models →
    dev predictions → freeze → verified load through the serving loader → predict on requests built
    by rules H1–H3, equal to the dev prediction file. Structure check only: the numbers come from
    synthetic fixture data and are never performance evidence."""
    from mlops_factory.cases.fraud_demo import MODELS
    from mlops_factory.cases.fraud_demo.candidate import freeze_candidate
    from mlops_factory.serving.loader import load_predictor

    root = make_project(base)
    stage_inputs(root)
    store = local_store(root)
    docs = train(root, store)
    paths = FactoryPaths(root)
    ids, records = dev_requests(root, np.arange(32))
    out: dict[str, Any] = {"case": CASE, "data": "synthetic fixture (not performance evidence)", "models": {}}
    for model in MODELS:
        fc = freeze_candidate(root, model, store, request_id="req-smoke", budget_reservation_id="res-smoke")
        loaded = load_predictor(paths, fc.digest)
        preds = loaded.predictor.predict(records)
        if len(preds) != len(records) or loaded.predictor.predict(records) != preds:
            raise RuntimeError(f"{model}: predictions are not one-per-record and deterministic")
        dev = pd.read_parquet(work(root) / "predictions" / model / "dev.parquet").set_index("row_id")["score"]
        if [p["fraud_score"] for p in preds] != [float(dev[i]) for i in ids]:
            raise RuntimeError(f"{model}: Predictor on built requests differs from the dev prediction file")
        out["models"][model] = {
            "mlflow_run_id": docs[model]["mlflow_run_id"],
            "candidate": fc.digest,
            "model_version": fc.manifest.run.mlflow_model_version,
            "predicted": len(preds),
            "review_recommended": sum(bool(p["review_recommended"]) for p in preds),
            "matches_dev_predictions": True,
        }
    return out
