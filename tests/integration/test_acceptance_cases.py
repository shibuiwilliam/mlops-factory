"""G04: the trusted acceptance adapters of fraud, forecast, recommendation, vision and nlp.

Each case gets a temporary project whose raw asset is a small synthetic fixture table (fraud: this
project's own generator with small parameters), split by the real D02 code (`data.build.build_case`):
structure checks only, never performance evidence. Candidates are frozen in that project with the
fixed interface schemas (`interfaces.cases`, R02 `freeze`) and evaluated by the evaluator's own
`acceptance._run`, with test scorers loaded through the `_loader` hook (`acceptance._Hooks`). The
case packages of U02–U06 (`mlops_factory.cases.*`) are neither imported nor read: the evaluator side
is checked against the interface rules, not against the agent-side builders (U07 compares both).

Labels, texts and items are compared inside the test and reduced to scalars or booleans before an
assertion where they come from the acceptance rows, so a failure message does not print them.
"""

from __future__ import annotations

import base64
import copy
import gzip
import io
import itertools
import math
import shutil
import sys
import zlib
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.metrics import average_precision_score, f1_score

from mlops_factory.canonical import canonical_bytes, digest_bytes, digest_file, digest_json
from mlops_factory.contracts.base import Role
from mlops_factory.contracts.contracts import DataContract, EvaluationContract
from mlops_factory.contracts.manifests import (
    DataManifest,
    EvaluationReport,
    FileEntry,
    Hypothesis,
    Resources,
    RunRecord,
    SourceRef,
    TrialInputs,
    TrialSpec,
)
from mlops_factory.contracts.registry import load_document
from mlops_factory.control.ledger import Ledger
from mlops_factory.data import fraud_generator as fg
from mlops_factory.data.build import build_case
from mlops_factory.evaluation import acceptance
from mlops_factory.evaluation import builders as bd
from mlops_factory.evaluation import bundle as eb
from mlops_factory.evaluation import case_adapters as ca
from mlops_factory.evaluation import cases as cs
from mlops_factory.evaluation import gate as gate_mod
from mlops_factory.evaluation.case_adapters import ADAPTERS, FraudAdapter, adapter_for
from mlops_factory.evaluation.cases import AcceptanceDataError, OutputField, OutputSchemaError, check_outputs
from mlops_factory.evaluation.gate import GateInputs, evaluate_gate
from mlops_factory.evaluation.intake import EvaluationRefused, Intake, IntakeRecord, holdout_identity
from mlops_factory.interfaces import cases as ic
from mlops_factory.interfaces.predictor import InvalidInput, PredictorInfo
from mlops_factory.interfaces.tracking import InMemoryTracking, ModelVersionInfo, RunInfo
from mlops_factory.lineage.freeze import (
    ArtifactInput,
    FreezeInputs,
    bundle_object_digest,
    freeze,
    load_candidate,
)
from mlops_factory.objects import object_dir
from mlops_factory.paths import FactoryPaths
from mlops_factory.policy.decide import ActorClaim, OperationRequest, PolicyContext, hash_token, load_policy
from mlops_factory.serving.loader import LoadedCandidate
from mlops_factory.snapshot import take_snapshot

REPO = Path(__file__).resolve().parents[2]
CASES = ("fraud_demo", "forecast_demo", "recommendation_demo", "vision_demo", "nlp_demo")
SEED = 20261115
T0 = datetime(2026, 11, 15, 1, 0, tzinfo=UTC)
PYPROJECT = '[project]\nname = "g04-fixture"\nversion = "0"\n\n[tool.mlops-factory]\nroot = true\n'
FRAUD_PARAMS = fg.FraudParams(
    n_customers=24,
    n_terminals=6,
    n_days=15,
    max_transactions=8000,
    takeovers_per_day=1.0,
    terminal_compromises_per_day=0.3,
    card_tests_per_day=0.6,
    correction_rate=0.03,
    never_arrives_rate=0.03,
    label_delay_days=1,  # labels of earlier acceptance rows reach later requests within the fixture
)
FORECAST_MISSING = pd.to_datetime(
    ["2012-08-31 20:00", "2012-08-31 21:00", "2012-09-05 03:00", "2012-09-10 12:00", "2012-09-15 18:00"]
)
HAM_WORDS = ("lunch", "later", "meeting", "home", "thanks", "see", "you", "soon", "call", "tonight", "bus")
SPAM_WORDS = ("prize", "claim", "winner", "free", "cash", "urgent", "offer", "reward")
H = timedelta(hours=1)


# ============================================================================ fixture projects


def _csv(df: pd.DataFrame) -> bytes:
    buf = io.StringIO()
    df.to_csv(buf, index=False, lineterminator="\n", date_format="%Y-%m-%dT%H:%M:%S.%fZ", float_format="%.6f")
    return buf.getvalue().encode()


def _raw_asset(paths: FactoryPaths, asset: str, case: str, kind: str, files: Mapping[str, bytes]) -> None:
    entries = []
    for rel, data in files.items():
        p = paths.raw / asset / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        entries.append(FileEntry(path=rel, digest=digest_bytes(data), bytes=len(data)))
    man = DataManifest(
        schema_version="factory.manifest.data/v1",
        asset_id=asset,
        kind=kind,  # type: ignore[arg-type]
        case=case,  # type: ignore[arg-type]
        source=SourceRef(
            url=f"fixture://g04/{asset}",
            license="generated test data (this project)",
            publisher="mlops-factory",
            generator="g04-fixture/1",
        ),
        files=entries,
        created_at=T0,
    )
    (paths.data / "manifests").mkdir(parents=True, exist_ok=True)
    (paths.data / "manifests" / f"{asset}.manifest.json").write_text(man.model_dump_json(indent=1))


def write_fraud(paths: FactoryPaths) -> None:
    tx, events = fg.generate(FRAUD_PARAMS)
    files = {"transactions.csv": _csv(tx), "label_events.csv": _csv(events)}
    _raw_asset(paths, "fraud-transactions-v1-lite", "fraud_demo", "synthetic", files)


def forecast_frame() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    idx = pd.date_range("2012-04-24 00:00", "2012-09-20 23:00", freq="h")
    n = len(idx)
    hr = idx.hour.to_numpy()
    base = 40 + 120 * np.exp(-((hr - 8) ** 2) / 4) + 150 * np.exp(-((hr - 17) ** 2) / 5)
    cnt = np.maximum(0, base * (1 + 0.1 * rng.normal(size=n))).round().astype(int)
    casual = (cnt * rng.uniform(0.1, 0.3, n)).round().astype(int)
    df = pd.DataFrame(
        {
            "instant": np.arange(1, n + 1),
            "dteday": idx.strftime("%Y-%m-%d"),
            "hr": hr,
            "season": (idx.month.to_numpy() % 12) // 3 + 1,
            "yr": 1,
            "mnth": idx.month.to_numpy(),
            "holiday": 0,
            "weekday": (idx.dayofweek.to_numpy() + 1) % 7,
            "workingday": (idx.dayofweek.to_numpy() < 5).astype(int),
            "weathersit": rng.integers(1, 4, n),
            "temp": rng.uniform(0.2, 0.8, n).round(2),
            "atemp": rng.uniform(0.2, 0.8, n).round(4),
            "hum": rng.uniform(0.3, 0.9, n).round(2),
            "windspeed": rng.uniform(0, 0.4, n).round(4),
            "casual": casual,
            "registered": cnt - casual,
            "cnt": cnt,
        }
    )
    return df[~idx.isin(FORECAST_MISSING)].reset_index(drop=True)


def write_forecast(paths: FactoryPaths) -> None:
    buf = io.StringIO()
    forecast_frame().to_csv(buf, index=False, lineterminator="\n", float_format="%.6f")
    _raw_asset(
        paths, "bike-sharing", "forecast_demo", "fixture", {"extracted/hour.csv": buf.getvalue().encode()}
    )


def retail_frame() -> pd.DataFrame:
    """Invoices Aug–Dec 2011: known customers, customers first seen in dev or in acceptance (cold
    start), items that exist only in the acceptance period, and the dirty lines D02 removes."""
    rng = np.random.default_rng(SEED)
    items = [f"{20000 + i}" for i in range(30)]
    future_only = ["29001", "29002", "29003"]
    rows: list[dict[str, Any]] = []
    k = 0
    for day in range(131):  # 2011-08-01 .. 2011-12-09
        for slot in range(3):
            when = pd.Timestamp("2011-08-01 08:00") + pd.Timedelta(days=day, hours=4 * slot)
            pool = list(range(12000, 12020))
            if when >= pd.Timestamp("2011-09-15"):
                pool += list(range(12020, 12025))  # first seen in dev: cold start at acceptance
            if when >= pd.Timestamp("2011-11-05"):
                pool += list(range(12025, 12030))  # first seen in acceptance
            cust: str | None = str(int(rng.choice(pool)))
            if rng.random() < 0.05:
                cust = None
            cancelled = rng.random() < 0.05
            inv = ("C" if cancelled else "") + str(536000 + k)
            k += 1
            choice = items + (future_only if when >= pd.Timestamp("2011-11-01") else [])
            for item in rng.choice(choice, size=int(rng.integers(1, 6)), replace=False):
                rows.append(
                    {
                        "InvoiceNo": inv,
                        "StockCode": str(item),
                        "Description": f"ITEM {item}",
                        "Quantity": int(rng.integers(1, 12)) * (-1 if cancelled else 1),
                        "InvoiceDate": when,
                        "UnitPrice": round(float(rng.uniform(0.3, 9)), 2) if rng.random() > 0.02 else 0.0,
                        "CustomerID": cust,
                        "Country": "United Kingdom" if int(cust or 0) % 7 else "France",
                    }
                )
            if rng.random() < 0.1:
                rows.append({**rows[-1], "StockCode": "POST", "Description": "POSTAGE"})
    frame = pd.DataFrame(rows)
    frame.insert(0, "row_id", (np.arange(len(frame)) + 2).astype(str))
    return frame


def write_retail(paths: FactoryPaths) -> None:
    xlsx = b"g04 fixture: the parsed rows are in the derived cache\n"
    _raw_asset(
        paths, "online-retail", "recommendation_demo", "fixture", {"extracted/Online Retail.xlsx": xlsx}
    )
    cache = paths.data / "derived" / "online-retail"
    cache.mkdir(parents=True, exist_ok=True)
    name = f"rows-{digest_file(paths.raw / 'online-retail/extracted/Online Retail.xlsx')[7:23]}.parquet"
    retail_frame().to_parquet(cache / name, index=False)


def vision_images(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    labels = (np.arange(n) % 10).astype(np.uint8)
    images = rng.integers(0, 120, size=(n, 28, 28), dtype=np.uint8)
    for i, y in enumerate(labels):
        images[i, 2 * int(y) : 2 * int(y) + 3, :] = 255  # a class signal the test scorer reads
    return images, labels


def _idx(arr: np.ndarray) -> bytes:
    if arr.ndim == 3:
        head = (2051).to_bytes(4, "big") + b"".join(int(d).to_bytes(4, "big") for d in arr.shape)
    else:
        head = (2049).to_bytes(4, "big") + len(arr).to_bytes(4, "big")
    return gzip.compress(head + arr.astype(np.uint8).tobytes(), mtime=0)


def write_vision(paths: FactoryPaths) -> None:
    xtr, ytr = vision_images(100, SEED)
    xte, yte = vision_images(60, SEED + 1)
    files = {
        "train-images-idx3-ubyte.gz": _idx(xtr),
        "train-labels-idx1-ubyte.gz": _idx(ytr),
        "t10k-images-idx3-ubyte.gz": _idx(xte),
        "t10k-labels-idx1-ubyte.gz": _idx(yte),
    }
    _raw_asset(paths, "fashion-mnist", "vision_demo", "fixture", files)


def nlp_lines() -> list[str]:
    """Synthetic messages (never real SMS) of three length classes; every text is distinct."""
    rng = np.random.default_rng(SEED)
    lines = []
    for i in range(300):
        spam = rng.random() < 0.25
        words = int((4, 15, 40)[i % 3])
        pool = SPAM_WORDS + HAM_WORDS[:4] if spam else HAM_WORDS
        text = " ".join(str(w) for w in rng.choice(pool, size=words)) + f" ref{i}"
        lines.append(f"{'spam' if spam else 'ham'}\t{text}")
    return lines


def write_nlp(paths: FactoryPaths) -> None:
    data = ("\n".join(nlp_lines()) + "\n").encode()
    _raw_asset(paths, "sms-spam", "nlp_demo", "fixture", {"extracted/SMSSpamCollection": data})


WRITERS: dict[str, Callable[[FactoryPaths], None]] = {
    "fraud_demo": write_fraud,
    "forecast_demo": write_forecast,
    "recommendation_demo": write_retail,
    "vision_demo": write_vision,
    "nlp_demo": write_nlp,
}


def make_project(base: Path, case: str) -> Path:
    root = base / f"proj-{case}"
    (root / "src").mkdir(parents=True)
    (root / "pyproject.toml").write_text(PYPROJECT)
    (root / "uv.lock").write_text("version = 1\n# fixture lock (hashed, never installed)\n")
    (root / "src" / "g04_fixture.py").write_text("# fixture source (hashed, never executed)\n")
    shutil.copytree(REPO / "contracts" / "cases" / case, root / "contracts" / "cases" / case)
    paths = FactoryPaths(root).ensure()
    WRITERS[case](paths)
    build_case(root, case)
    return root


def split_manifest(paths: FactoryPaths, case: str) -> DataManifest:
    return DataManifest.model_validate_json(
        (paths.data / "manifests" / f"{case}-split.manifest.json").read_text()
    )


def reco_catalog(paths: FactoryPaths) -> list[str]:
    """The test scorer's frozen catalog: train-period items by popularity (test side)."""
    train = pd.read_parquet(
        paths.data / "splits" / "recommendation_demo" / "train.parquet", columns=["StockCode"]
    )
    counts = Counter(str(v) for v in train["StockCode"])
    return sorted(counts, key=lambda i: (-counts[i], i))


def default_config(paths: FactoryPaths, case: str) -> dict[str, Any]:
    if case == "fraud_demo":
        return {"threshold": 1.5, "daily_review_cap": 5, "score_direction": ic.FRAUD_SCORE_DIRECTION}
    if case == "forecast_demo":
        return {"fallback": "seasonal_naive"}
    if case == "recommendation_demo":
        catalog = reco_catalog(paths)
        return {"catalog_size": len(catalog), "catalog_digest": digest_json(catalog)}
    if case == "vision_demo":
        return {"n_classes": 10}
    return {"threshold": 0.3, "score_direction": ic.NLP_SCORE_DIRECTION}


def freeze_model(
    root: Path,
    case: str,
    model_id: str,
    config: Mapping[str, Any],
    *,
    n: int,
    output_schema: Mapping[str, Any] | None = None,
) -> str:
    """Freeze one tiny JSON 'model' through R02 with the interface schemas (the candidate's rules
    live in the test scorer; the bundle only has to verify)."""
    paths = FactoryPaths(root)
    split = split_manifest(paths, case)
    cdir = root / "contracts" / "cases" / case
    contracts = {
        k: load_document(cdir / f"{k}.yaml").content_digest() for k in ("business", "data", "experiment")
    }
    job, trial_key, run_id = f"job-{model_id}-{n}", f"trial-{model_id}-{n}", f"run-{model_id}-{n}"
    rel = f"work/{case}/{job}/model.json"
    data = canonical_bytes({"model": model_id, "n": n, "config": dict(config)})
    (paths.factory / rel).parent.mkdir(parents=True, exist_ok=True)
    (paths.factory / rel).write_bytes(data)
    snap = take_snapshot(root)
    trial = TrialSpec(
        schema_version="factory.trial/v1",
        trial_key=trial_key,
        request_id="req-g04-freeze",
        case=case,  # type: ignore[arg-type]
        hypothesis=Hypothesis(
            claim="a fixed test scorer for the trusted acceptance adapter",
            mechanism="rules on the request fields only",
            falsify_if="never: structure check, not performance evidence",
        ),
        baseline_ref="none",
        change=f"{model_id} test scorer",
        model_id=model_id,
        config={"n": n},
        seed=0,
        device="cpu",
        profile="lite",
        inputs=TrialInputs(
            contract_digests=contracts,  # type: ignore[arg-type]
            source_digest=snap.digest,
            data_manifest=split.parents[0],
            split_manifest=split.content_digest(),
        ),
        budget_reservation_id=f"res-g04-{n}",
    )
    run = RunRecord(
        schema_version="factory.run/v1",
        trial_key=trial_key,
        job_id=job,
        attempt=1,
        state="succeeded",
        device="cpu",
        started_at=T0,
        ended_at=T0 + timedelta(seconds=n),
        resources=Resources(wall_seconds=1.0),
        mlflow_run_id=run_id,
        outputs=[FileEntry(path=rel, digest=digest_bytes(data), bytes=len(data))],
    )
    tracking = InMemoryTracking()
    tracking.add_run(
        RunInfo(
            run_id=run_id,
            experiment=case,
            status="FINISHED",
            tags={"factory.trial_key": trial_key},
            params={},
        )
    )
    name = f"{case}-{model_id}"
    tracking.add_version(
        ModelVersionInfo(name=name, version=n, run_id=run_id, source=f"runs:/{run_id}/bundle"),
        alias="challenger",
    )
    inputs = FreezeInputs(
        trial=trial,
        run=run,
        artifacts=(ArtifactInput(rel, "model/model.json", "json"),),
        input_schema=ic.input_schema(case),
        output_schema=dict(output_schema or ic.output_schema(case)),
        inference_config=dict(config),
        source=snap.as_dict(),
        model_name=name,
        model_version=n,
    )
    return freeze(paths, inputs, tracking, emit_lineage=False).digest


# ============================================================================ test scorers


Model = Callable[[dict[str, Any]], dict[str, Any]]
ModelFactory = Callable[[Any, FactoryPaths], Model]


def decode_png(text: str) -> tuple[dict[str, int], np.ndarray]:
    """A minimal independent PNG reader (filter type 0 only): IHDR fields and the pixels."""
    data = base64.b64decode(text, validate=True)
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pos, chunks = 8, []
    while pos < len(data):
        length = int.from_bytes(data[pos : pos + 4], "big")
        tag, body = data[pos + 4 : pos + 8], data[pos + 8 : pos + 8 + length]
        assert zlib.crc32(tag + body) == int.from_bytes(data[pos + 8 + length : pos + 12 + length], "big")
        chunks.append((tag, body))
        pos += 12 + length
    ihdr = chunks[0][1]
    head = {
        "width": int.from_bytes(ihdr[0:4], "big"),
        "height": int.from_bytes(ihdr[4:8], "big"),
        "bit_depth": ihdr[8],
        "colour_type": ihdr[9],
    }
    raw = zlib.decompress(b"".join(b for t, b in chunks if t == b"IDAT"))
    w = head["width"]
    rows = [raw[r * (w + 1) : (r + 1) * (w + 1)] for r in range(head["height"])]
    assert all(row[0] == 0 for row in rows)
    return head, np.frombuffer(b"".join(row[1:] for row in rows), dtype=np.uint8).reshape(head["height"], w)


def fraud_model(man: Any, _paths: FactoryPaths) -> Model:
    t = float(man.inference_config["threshold"])

    def fn(r: dict[str, Any]) -> dict[str, Any]:
        hist = r["customer_history"]
        mean = sum(e["amount"] for e in hist) / len(hist) if hist else 50.0
        known = sum(1 for e in [*hist, *r["terminal_history"]] if e["label"] == 1)
        score = r["amount"] / (mean + 1.0) + 0.05 * known
        return {
            "fraud_score": score,
            "threshold": t,
            "review_recommended": score >= t,
            "policy": "score_gte_threshold",
        }

    return fn


def forecast_model(_man: Any, _paths: FactoryPaths) -> Model:
    def fn(r: dict[str, Any]) -> dict[str, Any]:
        hist = r["history"]
        same = hist[-24]["cnt"]
        last = next((e["cnt"] for e in reversed(hist) if e["cnt"] is not None), None)
        pred = same if same is not None else (last if last is not None else 0.0)
        return {"target_time": r["origin"], "prediction": float(pred), "fallback": same is None}

    return fn


def reco_model(man: Any, paths: FactoryPaths) -> Model:
    catalog = reco_catalog(paths)[: int(man.inference_config["catalog_size"])]
    rank = {item: i for i, item in enumerate(catalog)}

    def fn(r: dict[str, Any]) -> dict[str, Any]:
        own = Counter(line["stock_code"] for line in r["history"] if line["stock_code"] in rank)
        ranked = sorted(catalog, key=lambda i: (-own[i], rank[i]))[: min(r["k"], len(catalog))]
        scores = [float(own[i]) + 1.0 / (2 + p) for p, i in enumerate(ranked)]
        return {"items": ranked, "scores": scores, "fallback": "none" if own else "no_usable_history"}

    return fn


def _softmax_label(signal: np.ndarray) -> dict[str, Any]:
    e = np.exp((signal - signal.max()) / 20.0)
    p = e / e.sum()
    return {"label": int(np.argmax(p)), **{f"score_{k}": float(p[k]) for k in range(10)}}


def vision_model(_man: Any, _paths: FactoryPaths) -> Model:
    def fn(r: dict[str, Any]) -> dict[str, Any]:
        _head, img = decode_png(r["image_png"])
        return _softmax_label(np.asarray([img[2 * k : 2 * k + 3].mean() for k in range(10)]))

    return fn


def nlp_model(man: Any, _paths: FactoryPaths) -> Model:
    t = float(man.inference_config["threshold"])

    def fn(r: dict[str, Any]) -> dict[str, Any]:
        words = r["text"].split()
        score = sum(w in SPAM_WORDS for w in words) / max(1, len(words))
        return {"spam_score": score, "threshold": t, "label": "spam" if score >= t else "ham"}

    return fn


MODELS: dict[str, ModelFactory] = {
    "fraud_demo": fraud_model,
    "forecast_demo": forecast_model,
    "recommendation_demo": reco_model,
    "vision_demo": vision_model,
    "nlp_demo": nlp_model,
}


def acceptance_frame(paths: FactoryPaths, case: str, columns: Sequence[str] | None = None) -> pd.DataFrame:
    return pd.read_parquet(paths.operator / "acceptance" / case / "acceptance.parquet", columns=columns)


def vision_acceptance(paths: FactoryPaths) -> dict[str, np.ndarray]:
    with np.load(paths.operator / "acceptance" / "vision_demo" / "acceptance.npz", allow_pickle=False) as z:
        return {k: np.asarray(z[k]) for k in ("images", "labels", "row_ids")}


def oracle(case: str, *, inverted: bool = False) -> ModelFactory:
    """A scorer that knows the acceptance truth (read by the *test* from the operator file): it
    shows that even perfect (or perfectly wrong) predictions cannot pass under unknown thresholds."""

    def factory(man: Any, paths: FactoryPaths) -> Model:
        if case == "vision_demo":
            acc = vision_acceptance(paths)
            truth = {
                digest_bytes(img.tobytes()): int(y)
                for img, y in zip(acc["images"], acc["labels"], strict=True)
            }

            def vfn(r: dict[str, Any]) -> dict[str, Any]:
                y = truth[digest_bytes(decode_png(r["image_png"])[1].tobytes())]
                signal = np.zeros(10)
                signal[(y + 1) % 10 if inverted else y] = 200.0
                return _softmax_label(signal)

            return vfn
        if case == "recommendation_demo":
            base = reco_model(man, paths)
            return base  # (not needed: ranking oracles are covered by the fixed scorer)
        if case == "fraud_demo":
            acc = acceptance_frame(
                paths, case, ["tx_time", "customer_id", "terminal_id", "amount", "is_fraud"]
            )
            keys = {
                (ic.canonical_time(t), c, m, float(a)): int(y)
                for t, c, m, a, y in acc.itertuples(index=False, name=None)
            }

            def ffn(r: dict[str, Any]) -> dict[str, Any]:
                y = keys[(r["tx_time"], r["customer_id"], r["terminal_id"], r["amount"])]
                s = float(1 - y if inverted else y)
                return {
                    "fraud_score": s,
                    "threshold": 0.5,
                    "review_recommended": s >= 0.5,
                    "policy": "oracle",
                }

            return ffn
        if case == "forecast_demo":
            acc = acceptance_frame(paths, case, ["ts", "cnt"]).dropna()
            cnt = {ic.canonical_time(t): float(v) for t, v in acc.itertuples(index=False, name=None)}

            def tfn(r: dict[str, Any]) -> dict[str, Any]:
                v = cnt[r["origin"]] + (100.0 if inverted else 0.0)
                return {"target_time": r["origin"], "prediction": v, "fallback": False}

            return tfn
        acc = acceptance_frame(paths, case, ["text", "label"])
        spam = {t: lab == "spam" for t, lab in acc.itertuples(index=False, name=None)}

        def nfn(r: dict[str, Any]) -> dict[str, Any]:
            s = float(spam[r["text"]] != inverted)
            return {"spam_score": s, "threshold": 0.5, "label": "spam" if s >= 0.5 else "ham"}

        return nfn

    return factory


Transform = Callable[[list[dict[str, Any]]], Any]


class Scorer:
    """A Predictor for the interface schemas: validates the field set, records what it receives
    (copies, for the test's own inspection), and can rewrite its outputs (a misbehaving candidate)."""

    def __init__(
        self,
        man: Any,
        digest: str,
        fn: Model,
        *,
        max_batch: int,
        calls: list[list[dict[str, Any]]] | None,
        transform: Transform | None,
    ) -> None:
        self._info = PredictorInfo(
            case=man.case,
            candidate=digest,
            model_id=man.model_id,
            model_version=man.run.mlflow_model_version,
            input_schema=man.input_schema,
            output_schema=man.output_schema,
            preprocess_version="g04-test-1",
            max_batch=max_batch,
        )
        self.fn, self.calls, self.transform = fn, calls, transform
        self.fields = sorted(f["name"] for f in ic.input_schema(man.case)["fields"])

    @property
    def info(self) -> PredictorInfo:
        return self._info

    def validate(self, records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        if len(records) > self._info.max_batch:
            raise InvalidInput([{"index": -1, "field": "*", "error": "too many records"}])
        errors = [
            {"index": i, "field": "*", "error": "fields differ from the interface"}
            for i, r in enumerate(records)
            if sorted(r) != self.fields
        ]
        if errors:
            raise InvalidInput(errors)
        return [dict(r) for r in records]

    def predict(self, records: Sequence[Mapping[str, Any]]) -> Any:
        rows = self.validate(records)
        if self.calls is not None:
            self.calls.append(copy.deepcopy(rows))
        out = [self.fn(r) for r in rows]
        return self.transform(out) if self.transform else out

    def warmup(self) -> None:
        return None


def loader(
    factory: ModelFactory,
    *,
    calls: list[list[dict[str, Any]]] | None = None,
    transform: Transform | None = None,
    max_batch: int = 64,
    scorer: type[Scorer] | None = None,
) -> Callable[[FactoryPaths, str], LoadedCandidate]:
    def load(paths: FactoryPaths, digest: str) -> LoadedCandidate:
        man = load_candidate(paths, digest)
        obj = bundle_object_digest(man)
        scorer_obj = (scorer or Scorer)(
            man, digest, factory(man, paths), max_batch=max_batch, calls=calls, transform=transform
        )
        return LoadedCandidate(digest, obj, object_dir(paths.objects, obj), man, scorer_obj, False)  # type: ignore[arg-type]

    return load


# ============================================================================ evaluation runs


def contracts(root: Path, case: str) -> tuple[EvaluationContract, DataContract]:
    d = root / "contracts" / "cases" / case
    ev = load_document(d / "evaluation.yaml", expect=EvaluationContract)
    data = load_document(d / "data.yaml", expect=DataContract)
    assert isinstance(ev, EvaluationContract) and isinstance(data, DataContract)
    return ev, data


def run_eval(
    root: Path,
    case: str,
    candidate: str,
    baseline: str | None = None,
    *,
    factory: ModelFactory | None = None,
    calls: list[list[dict[str, Any]]] | None = None,
    transform: Transform | None = None,
    max_batch: int = 64,
    adapter: Any = None,
    scorer: type[Scorer] | None = None,
) -> EvaluationReport:
    """The evaluator's own `_run` on an admitted-looking record (submit's code checks need the real
    case packages of U02–U06, which this task does not use; U07 runs the whole intake)."""
    paths = FactoryPaths(root)
    adapter = adapter or adapter_for(case)
    man = load_candidate(paths, candidate)
    base = load_candidate(paths, baseline) if baseline else None
    evaluation, data = contracts(root, case)
    rows = adapter.read_rows(paths)
    rec = IntakeRecord(
        intake_id="intake-g04",
        candidate=candidate,
        evaluation_contract=evaluation.content_digest(),
        case=case,
        request_id="req-g04",
        holdout=holdout_identity(case, adapter.row_ids(rows)),
        holdout_seq=1,
        request_seq=1,
        baseline=baseline,
        evaluator=eb.evaluator_digest(),
        inputs={
            "acceptance_file": digest_bytes(rows),
            "candidate_object": bundle_object_digest(man),
            "baseline_object": bundle_object_digest(base) if base else None,
            "max_per_holdout": evaluation.max_candidates_per_holdout,
        },
        state="running",
        version=1,
        attempts=1,
        report=None,
        verdict=None,
        refusal=None,
        outcome=None,
        admitted_at="2026-11-15T02:00:00Z",
        updated_at="2026-11-15T02:00:00Z",
    )
    prep = acceptance._Prepared(
        adapter=adapter, manifest=man, baseline=base, evaluation=evaluation, data=data
    )
    hooks = acceptance._Hooks.of(
        None,
        loader(factory or MODELS[case], calls=calls, transform=transform, max_batch=max_batch, scorer=scorer),
    )
    return acceptance._run(paths, rec, prep, hooks, lambda: None)


@dataclass
class World:
    """Fixture projects built on first use (per xdist worker); tests that change files use a copy."""

    base: Path
    roots: dict[str, Path] = field(default_factory=dict)
    frozen: dict[tuple[str, str], str] = field(default_factory=dict)

    def root(self, case: str) -> Path:
        if case not in self.roots:
            root = make_project(self.base, case)
            paths = FactoryPaths(root)
            self.frozen[(case, "candidate")] = freeze_model(
                root, case, "scorer", default_config(paths, case), n=1
            )
            other = dict(default_config(paths, case))
            if case in ("fraud_demo", "nlp_demo"):
                other["threshold"] = float(other["threshold"]) * 1.5
            self.frozen[(case, "baseline")] = freeze_model(root, case, "baseline", other, n=2)
            self.roots[case] = root
        return self.roots[case]

    def candidate(self, case: str, role: str = "candidate") -> str:
        self.root(case)
        return self.frozen[(case, role)]

    def copy(self, case: str, dest: Path) -> Path:
        out = dest / f"copy-{case}"
        shutil.copytree(self.root(case), out, symlinks=True)
        return out


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> World:
    return World(tmp_path_factory.mktemp("g04"))


def codes(reasons: Sequence[str]) -> list[str]:
    return [r.split(":", 1)[0] for r in reasons]


def metric(report: EvaluationReport, name: str) -> Any:
    return next(m for m in report.metrics if m.name == name)


# ============================================================================ interface conformance


def _value_follows(spec: Mapping[str, Any], value: Any) -> bool:
    dtype = spec["dtype"]
    if value is None:
        return bool(spec.get("nullable"))
    if dtype == "time":
        try:
            ic.parse_time(value)
        except ic.TimeFormatError:
            return False
        return True
    if dtype == "float":
        return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)
    if dtype == "int":
        return isinstance(value, int) and not isinstance(value, bool)
    if dtype == "str":
        return isinstance(value, str) and len(value) <= spec.get("max_chars", 10**9)
    if dtype == "object":
        return _record_follows(spec["item_fields"], value)
    if dtype == "list[object]":
        return (
            isinstance(value, list)
            and len(value) <= spec["max_items"]
            and all(_record_follows(spec["item_fields"], v) for v in value)
        )
    return False


def _record_follows(fields: Sequence[Mapping[str, Any]], record: Any) -> bool:
    return (
        isinstance(record, dict)
        and set(record) == {f["name"] for f in fields}
        and all(_value_follows(f, record[f["name"]]) for f in fields)
    )


def follows_interface(case: str, record: Any) -> bool:
    """An independent reading of `interfaces.cases.input_schema(case)` (no row id, no extra field)."""
    return _record_follows(ic.input_schema(case)["fields"], record)


# ============================================================================ G04-S1


def _t(text: str) -> pd.Timestamp:
    return pd.Timestamp(text)


def _ts(text: str) -> pd.Timestamp:
    """A request time as a pandas UTC timestamp (the tz the split files use)."""
    return pd.Timestamp(ic.parse_time(text)).tz_convert("UTC")


def _times(values: Sequence[str]) -> pd.Series:
    return pd.Series(pd.to_datetime(list(values), utc=True, format="ISO8601"))


def test_trusted_builders_follow_the_history_rules() -> None:
    # -- fraud H1–H3
    tx = pd.DataFrame(
        [
            ("a0", "2026-01-30T11:59:59.999999Z", "c1", "t9", 1.0),  # T - 30d - 1us: outside the window
            ("a1", "2026-01-30T12:00:00.000000Z", "c1", "t9", 2.0),  # T - 30d: inside
            ("a2", "2026-02-27T12:00:00.000000Z", "c1", "t1", 3.0),
            ("x2", "2026-02-28T12:00:00.000000Z", "c1", "t2", 4.5),  # tie with x1: ordered by id
            ("x1", "2026-02-28T12:00:00.000000Z", "c1", "t2", 4.0),
            ("a4", "2026-02-28T12:00:00.000000Z", "c2", "t1", 5.0),
            ("tgt", "2026-03-01T12:00:00.000000Z", "c1", "t1", 9.0),  # the request (acceptance row)
            ("s1", "2026-03-01T12:00:00.000000Z", "c1", "t1", 6.0),  # same instant: not before T
            ("fut", "2026-03-01T12:00:01.000000Z", "c1", "t1", 7.0),  # future
            ("tgt2", "2026-03-09T12:00:00.000000Z", "c1", "t1", 8.0),  # a later acceptance row
        ],
        columns=["transaction_id", "tx_time", "customer_id", "terminal_id", "amount"],
    )
    tx["tx_time"] = _times(tx["tx_time"])
    events = pd.DataFrame(
        [
            ("a1", 0, "2026-02-06T12:00:00Z", 1),
            ("a2", 0, "2026-02-28T12:00:00Z", 1),  # first disclosure (wrong) ...
            ("a2", 1, "2026-03-02T12:00:00Z", 2),  # ... corrected after T: not visible at T
            ("x1", 1, "2026-03-01T12:00:00Z", 1),  # observed exactly at T: visible
            ("a4", 0, "2026-02-28T13:00:00Z", 1),
            ("a4", 1, "2026-03-01T11:00:00Z", 2),  # correction observed before T: the latest wins
            ("tgt", 1, "2026-03-08T12:00:00Z", 1),  # the request's own label, observed a week later
        ],
        columns=["transaction_id", "label", "observed_at", "version"],
    )
    events["observed_at"] = _times(events["observed_at"])
    targets = pd.DataFrame({"row_id": ["tgt", "tgt2"], "transaction_id": ["tgt", "tgt2"]})
    req = bd.fraud_requests(tx, events, targets)

    def entry(t: str, amount: float, label: int | None, observed: str | None) -> dict[str, Any]:
        return {"tx_time": t, "amount": amount, "label": label, "label_observed_at": observed}

    first = req.records[0]
    assert first == {
        "tx_time": "2026-03-01T12:00:00.000000Z",
        "customer_id": "c1",
        "terminal_id": "t1",
        "amount": 9.0,
        "customer_history": [
            entry("2026-01-30T12:00:00.000000Z", 2.0, 0, "2026-02-06T12:00:00.000000Z"),
            entry("2026-02-27T12:00:00.000000Z", 3.0, 0, "2026-02-28T12:00:00.000000Z"),
            entry("2026-02-28T12:00:00.000000Z", 4.0, 1, "2026-03-01T12:00:00.000000Z"),
            entry("2026-02-28T12:00:00.000000Z", 4.5, None, None),
        ],
        "terminal_history": [
            entry("2026-02-27T12:00:00.000000Z", 3.0, 0, "2026-02-28T12:00:00.000000Z"),
            entry("2026-02-28T12:00:00.000000Z", 5.0, 1, "2026-03-01T11:00:00.000000Z"),
        ],
    }
    later = req.records[1]
    by_amount = {e["amount"]: e for e in later["customer_history"]}
    assert by_amount[9.0]["label"] == 1  # tgt's label is observed before tgt2
    assert by_amount[3.0]["label"] == 1  # ... and so is a2's correction
    assert 2.0 not in by_amount  # a1 left the 30-day window
    assert list(req.latest_revealed) == [-1, 0]  # tgt2 carries tgt's label: never one predict call
    assert list(req.prior_customer_transactions) == [5, 8] and list(req.days) == ["2026-03-01", "2026-03-09"]
    assert req.row_ids == ("tgt", "tgt2") and all(follows_interface("fraud_demo", r) for r in req.records)
    first["customer_history"].clear()  # a candidate mutating its input cannot change the next request
    assert len(req.records[0]["customer_history"]) == 4

    # -- forecast F1–F3
    origin = _t("2012-09-10T12:00:00Z")
    hours = pd.date_range(origin - 340 * H, origin + 2 * H, freq="h")
    observed = pd.DataFrame(
        {
            "ts": hours,
            "cnt": np.arange(len(hours), dtype=float),
            "weathersit": 2,
            "temp": 0.5,
            "atemp": 0.4,
            "hum": 0.6,
            "windspeed": 0.1,
        }
    )
    observed = observed[observed["ts"] != origin - 5 * H].reset_index(drop=True)  # an hour without a row
    observed.loc[observed["ts"] == origin - 3 * H, ["cnt", "temp"]] = np.nan  # a row lacking values
    cal = {"season": 3, "yr": 1, "mnth": 9, "hr": 12, "holiday": 0, "weekday": 1, "workingday": 1}
    targets_f = pd.DataFrame(
        [
            {"row_id": "2012-09-10T12", "ts": origin, **cal},
            {"row_id": "2012-09-10T13", "ts": origin + H, **{**cal, "hr": 13}},
        ]
    )
    freq = bd.forecast_requests(observed, targets_f)
    r0 = freq.records[0]
    hist = r0["history"]
    assert (r0["origin"], r0["horizon_hours"], r0["calendar"]) == ("2012-09-10T12:00:00.000000Z", 1, cal)
    assert len(hist) == ic.FORECAST_HISTORY_HOURS
    stamps = [ic.parse_time(e["ts"]) for e in hist]
    assert stamps[0] == (origin - 336 * H).to_pydatetime() and stamps[-1] == (origin - H).to_pydatetime()
    assert all(b - a == H for a, b in itertools.pairwise(stamps))  # every hour, increasing
    gap = hist[-5]
    assert gap == {"ts": "2012-09-10T07:00:00.000000Z", **dict.fromkeys(("cnt", *ic.FORECAST_WEATHER))}
    lacking = hist[-3]
    assert lacking["cnt"] is None and lacking["temp"] is None and lacking["hum"] == 0.6
    expected_last = float(observed.loc[observed["ts"] == origin - H, "cnt"].iloc[0])
    assert hist[-1]["cnt"] == expected_last and hist[-1]["weathersit"] == 2
    assert list(freq.latest_revealed) == [-1, 0] and freq.origins[1] == "2012-09-10T13:00:00.000000Z"
    assert all(follows_interface("forecast_demo", r) for r in freq.records)
    with pytest.raises(AcceptanceDataError):
        bd.forecast_requests(observed, targets_f.assign(hr=5))  # calendar.hr must be the origin's hour

    # -- recommendation R1–R3
    def line(
        row: int, inv: str, code: str, qty: int, when: str, cust: str, country: str = "United Kingdom"
    ) -> dict[str, Any]:
        return {
            "row_id": str(row),
            "InvoiceNo": inv,
            "StockCode": code,
            "Quantity": qty,
            "InvoiceDate": _t(when + "Z"),
            "UnitPrice": 1.25,
            "CustomerID": cust,
            "Country": country,
        }

    train = pd.DataFrame(
        [
            line(5, "536001", "20002", 1, "2011-08-01T10:00:00", "1"),
            line(3, "536001", "20001", 2, "2011-08-01T10:00:00", "1"),  # same invoice: by row number
            line(9, "C536009", "20001", -1, "2011-08-02T10:00:00", "1"),  # a cancellation is kept (R2)
            line(8, "536002", "POST", 1, "2011-08-02T10:00:00", "1"),  # same time: by invoice number
            line(7, "536003", "20009", 4, "2011-08-03T10:00:00", "2"),  # another customer
        ]
    )
    dev = pd.DataFrame(
        [
            line(20, "570001", "20003", 0, "2011-10-10T09:00:00", "1", "EIRE"),  # non-positive qty kept
            line(21, "570002", "20004", 1, "2011-11-05T10:00:00", "1", "Spain"),  # at as_of: not before it
            line(22, "570003", "20005", 1, "2011-11-06T10:00:00", "1"),  # after as_of
            line(23, "570004", "20006", 1, "2011-10-11T09:00:00", "4"),  # dev only: cold start
        ]
    )
    baskets = pd.DataFrame(
        [
            {
                "InvoiceNo": "581002",
                "InvoiceDate": _t("2011-11-05T10:00:00Z"),
                "CustomerID": "1",
                "Country": "France",
            },
            {
                "InvoiceNo": "581001",
                "InvoiceDate": _t("2011-11-05T10:00:00Z"),
                "CustomerID": "1",
                "Country": "France",
            },
            {
                "InvoiceNo": "581003",
                "InvoiceDate": _t("2011-11-20T10:00:00Z"),
                "CustomerID": "1",
                "Country": "France",
            },
            {
                "InvoiceNo": "581004",
                "InvoiceDate": _t("2011-11-07T10:00:00Z"),
                "CustomerID": "4",
                "Country": "EIRE",
            },
        ]
    )
    reco = bd.recommendation_requests(train, dev, baskets, k=10)
    assert reco.row_ids == ("581001", "581004")  # first basket: smallest (time, invoice number)

    def rline(inv: str, when: str, code: str, qty: int) -> dict[str, Any]:
        return {
            "invoice_no": inv,
            "invoice_date": when,
            "stock_code": code,
            "quantity": qty,
            "unit_price": 1.25,
        }

    # R4: the Country of the latest line before as_of (570001, EIRE) — not the predicted basket's
    # (France) and not a line at/after as_of (Spain); review of U07
    assert reco.records[0] == {
        "customer_id": "1",
        "country": "EIRE",
        "as_of": "2011-11-05T10:00:00.000000Z",
        "k": 10,
        "history": [
            rline("536001", "2011-08-01T10:00:00.000000Z", "20001", 2),
            rline("536001", "2011-08-01T10:00:00.000000Z", "20002", 1),
            rline("536002", "2011-08-02T10:00:00.000000Z", "POST", 1),
            rline("C536009", "2011-08-02T10:00:00.000000Z", "20001", -1),
            rline("570001", "2011-10-10T09:00:00.000000Z", "20003", 0),
        ],
    }
    assert [len(r["history"]) for r in reco.records] == [5, 1] and list(reco.known) == [True, False]
    assert reco.records[1]["country"] == "United Kingdom"  # customer 4: its one dev line before as_of
    no_history = pd.DataFrame(
        [{"InvoiceNo": "581009", "InvoiceDate": _t("2011-11-08T10:00:00Z"), "CustomerID": "77"}]
    )
    assert bd.recommendation_requests(train, dev, no_history, k=10).records[0]["country"] is None
    assert all(follows_interface("recommendation_demo", r) for r in reco.records)
    long = pd.DataFrame(
        [
            line(100 + i, f"5{i:05d}", "20001", 1, str(_t("2011-01-01T00:00:00") + i * H), "9")
            for i in range(5003)
        ]
    )
    one = pd.DataFrame(
        [
            {
                "InvoiceNo": "590001",
                "InvoiceDate": _t("2011-11-10T00:00:00Z"),
                "CustomerID": "9",
                "Country": "UK",
            }
        ]
    )
    capped = bd.recommendation_requests(long, dev.iloc[0:0], one, k=10).records[0]["history"]
    assert len(capped) == ic.RECO_MAX_HISTORY_LINES and capped[0]["invoice_no"] == "500003"  # the most recent

    # -- vision V1
    images, _labels = vision_images(12, SEED + 7)
    for img in images:
        rec = bd.vision_request(img)
        head, pixels = decode_png(rec["image_png"])
        assert head == {"width": 28, "height": 28, "bit_depth": 8, "colour_type": 0}
        assert np.array_equal(pixels, img)  # raw uint8 values, never normalised or resized (V2)
        assert len(base64.b64decode(rec["image_png"])) <= ic.VISION_MAX_PNG_BYTES
        assert follows_interface("vision_demo", rec) and not rec["image_png"].startswith("data:")
    for bad in (images[0][:27], images[0].astype(np.uint16), np.stack([images[0]] * 3, axis=-1)):
        with pytest.raises(AcceptanceDataError):
            bd.vision_request(bad)

    # -- nlp N1
    for text in ("ok", "x" * ic.NLP_MAX_CHARS, "café ☃ +44 7700 900123"):
        assert bd.nlp_request(text) == {"text": text}
    for text in ("", "   \n", "a\x00b", "x" * (ic.NLP_MAX_CHARS + 1), None, "a\ud800b"):  # lone surrogate
        with pytest.raises(AcceptanceDataError):
            bd.nlp_request(text)


def _fraud_frames(paths: FactoryPaths) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cols = ["transaction_id", "tx_time", "customer_id", "terminal_id", "amount"]
    s = paths.data / "splits" / "fraud_demo"
    acc_dir = paths.operator / "acceptance" / "fraud_demo"
    acc = pd.read_parquet(acc_dir / "acceptance.parquet", columns=["row_id", *cols])
    visible = pd.concat(
        [pd.read_parquet(s / f"{n}.parquet", columns=cols) for n in ("train", "dev")] + [acc[cols]]
    )
    ev_cols = ["transaction_id", "label", "observed_at", "version"]
    events = pd.concat(
        [pd.read_parquet(s / f"{n}_label_events.parquet", columns=ev_cols) for n in ("train", "dev")]
        + [pd.read_parquet(acc_dir / "acceptance_label_events.parquet", columns=ev_cols)],
        ignore_index=True,
    )
    return visible.reset_index(drop=True), events, acc[["row_id", "transaction_id"]]


def test_injected_future_rows_never_reach_a_request(world: World, tmp_path: Path) -> None:
    # -- fraud: a future transaction and label
    paths = FactoryPaths(world.root("fraud_demo"))
    visible, events, targets = _fraud_frames(paths)
    clean = bd.fraud_requests(visible, events, targets)
    rows = [5, len(clean.row_ids) // 2, len(clean.row_ids) - 1]
    for r in rows:
        req = clean.records[r]
        at = ic.parse_time(req["tx_time"])
        hist_tid = visible.loc[
            (visible["customer_id"] == req["customer_id"])
            & (visible["tx_time"] < pd.Timestamp(at))
            & (visible["tx_time"] >= pd.Timestamp(at) - timedelta(days=30)),
            "transaction_id",
        ]
        future_tx = pd.DataFrame(
            [
                {
                    "transaction_id": "inj-future",
                    "tx_time": pd.Timestamp(at) + timedelta(microseconds=1),
                    "customer_id": req["customer_id"],
                    "terminal_id": req["terminal_id"],
                    "amount": 999.0,
                }
            ]
        )
        future_tx["tx_time"] = future_tx["tx_time"].dt.tz_convert("UTC")
        injected_events = [events]
        if len(hist_tid):  # a label of a history transaction observed one microsecond after T
            injected_events.append(
                pd.DataFrame(
                    [
                        {
                            "transaction_id": hist_tid.iloc[-1],
                            "label": 1,
                            "observed_at": pd.Timestamp(at) + timedelta(microseconds=1),
                            "version": 99,
                        }
                    ]
                ).astype({"observed_at": events["observed_at"].dtype})
            )
        dirty = bd.fraud_requests(
            pd.concat([visible, future_tx], ignore_index=True),
            pd.concat(injected_events, ignore_index=True),
            targets,
        )
        assert dirty.records[r] == req, r
        assert all(
            e["tx_time"] < req["tx_time"] or ic.parse_time(e["tx_time"]) < at for e in req["customer_history"]
        )

    # -- forecast: observations at and after the origin
    fpaths = FactoryPaths(world.root("forecast_demo"))
    s = fpaths.data / "splits" / "forecast_demo"
    cols = ["ts", "cnt", *ic.FORECAST_WEATHER]
    acc = pd.read_parquet(fpaths.operator / "acceptance" / "forecast_demo" / "acceptance.parquet")
    observed = pd.concat(
        [pd.read_parquet(s / f"{n}.parquet", columns=cols) for n in ("train", "dev")] + [acc[cols]],
        ignore_index=True,
    )
    targets_f = acc.loc[~acc["target_missing"], ["row_id", "ts", *ic.FORECAST_CALENDAR]]
    clean_f = bd.forecast_requests(observed, targets_f)
    for r in (0, 100, len(clean_f.row_ids) - 1):
        origin = _ts(clean_f.origins[r])
        dirty_obs = observed.copy()
        later = dirty_obs["ts"] >= origin  # the target interval's own demand/weather and every later hour
        dirty_obs.loc[later, ["cnt", "temp"]] = [10_000.0, 0.99]
        dirty_f = bd.forecast_requests(dirty_obs, targets_f)
        assert dirty_f.records[r] == clean_f.records[r], r
        assert all(ic.parse_time(e["ts"]) <= origin - H for e in clean_f.records[r]["history"])

    # -- recommendation: lines at and after as_of
    rpaths = FactoryPaths(world.root("recommendation_demo"))
    s = rpaths.data / "splits" / "recommendation_demo"
    train = pd.read_parquet(s / "train.parquet", columns=list(bd.LINE_COLUMNS))
    dev = pd.read_parquet(s / "dev.parquet", columns=list(bd.LINE_COLUMNS))
    baskets = pd.read_parquet(
        rpaths.operator / "acceptance" / "recommendation_demo" / "acceptance.parquet",
        columns=list(bd.BASKET_COLUMNS),
    )
    clean_r = bd.recommendation_requests(train, dev, baskets, k=10)
    for r in (0, len(clean_r.row_ids) - 1):
        req = clean_r.records[r]
        at = _ts(req["as_of"])
        inject = dev.iloc[:2].copy()
        inject["CustomerID"] = req["customer_id"]
        inject["InvoiceDate"] = pd.Series([at, at + timedelta(days=1)], index=inject.index).astype(
            dev["InvoiceDate"].dtype
        )
        inject["row_id"] = ["9000001", "9000002"]
        dirty_r = bd.recommendation_requests(
            train, pd.concat([dev, inject], ignore_index=True), baskets, k=10
        )
        assert dirty_r.records[r] == req, r
        before = inject.iloc[:1].assign(InvoiceDate=at - timedelta(seconds=1), row_id="9000003")
        before = before.astype({"InvoiceDate": dev["InvoiceDate"].dtype})
        seen = bd.recommendation_requests(train, pd.concat([dev, before], ignore_index=True), baskets, k=10)
        assert len(seen.records[r]["history"]) == len(req["history"]) + 1  # a past line does reach it

    # -- end to end: what the scorer receives
    calls: list[list[dict[str, Any]]] = []
    run_eval(world.root("fraud_demo"), "fraud_demo", world.candidate("fraud_demo"), calls=calls, max_batch=64)
    received = [r for call in calls for r in call]
    assert len(received) == len(clean.row_ids) and all(follows_interface("fraud_demo", r) for r in received)
    for r in received:
        at = ic.parse_time(r["tx_time"])
        for e in [*r["customer_history"], *r["terminal_history"]]:
            assert ic.parse_time(e["tx_time"]) < at
            assert e["label"] is None or ic.parse_time(e["label_observed_at"]) <= at
    for call in calls:  # no call holds a row whose observed label another request of the call carries
        own = {(r["tx_time"], r["amount"]) for r in call}
        carried = {
            (e["tx_time"], e["amount"])
            for r in call
            for e in [*r["customer_history"], *r["terminal_history"]]
            if e["label"] is not None
        }
        assert not own & carried
    assert max(len(c) for c in calls) == 64 and int((clean.latest_revealed >= 0).sum()) > 0

    calls_f: list[list[dict[str, Any]]] = []
    run_eval(world.root("forecast_demo"), "forecast_demo", world.candidate("forecast_demo"), calls=calls_f)
    assert [len(c) for c in calls_f] == [1] * len(clean_f.row_ids)  # each hour reveals the previous one
    assert [c[0]["origin"] for c in calls_f] == list(clean_f.origins)  # in time order

    # -- split files the evaluator did not verify
    root = world.copy("fraud_demo", tmp_path)
    tpaths = FactoryPaths(root)
    train_file = tpaths.data / "splits" / "fraud_demo" / "train.parquet"
    frame = pd.read_parquet(train_file)
    extra = frame.iloc[[-1]].copy()
    extra["transaction_id"] = extra["row_id"] = "inj-train"
    extra["tx_time"] = pd.Timestamp("2026-12-31T00:00:00Z")
    pd.concat([frame, extra], ignore_index=True).to_parquet(train_file, index=False)
    tampered: list[list[dict[str, Any]]] = []
    with pytest.raises(EvaluationRefused) as refused:
        run_eval(root, "fraud_demo", world.candidate("fraud_demo"), calls=tampered)
    assert refused.value.reason == "holdout_changed" and tampered == []


# ============================================================================ G04-S2


class OrderRecording(FraudAdapter):
    """The fraud adapter with a log of the evaluator's calls (not registered: test-only)."""

    def __init__(self) -> None:
        self.log: list[str] = []

    def inputs(self, *a: Any, **kw: Any) -> Any:
        self.log.append("inputs")
        return super().inputs(*a, **kw)

    def predictions(self, *a: Any, **kw: Any) -> Any:
        self.log.append("predictions")
        return super().predictions(*a, **kw)

    def labels(self, *a: Any, **kw: Any) -> Any:
        self.log.append("labels")
        return super().labels(*a, **kw)


def _parquet_without(path: Path, drop: Sequence[str]) -> bytes:
    frame = pd.read_parquet(path)
    buf = io.BytesIO()
    frame.drop(columns=list(drop)).to_parquet(buf, index=False)
    return buf.getvalue()


def _history(paths: FactoryPaths, case: str) -> dict[str, bytes]:
    return {
        p.relative_to(paths.factory).as_posix(): p.read_bytes()
        for p in adapter_for(case).history_files(paths)
    }


def test_truth_and_population_per_case(world: World) -> None:
    # fraud: every acceptance row, truth = the synthetic is_fraud (labels that never arrive included)
    paths = FactoryPaths(world.root("fraud_demo"))
    ev, data = contracts(world.root("fraud_demo"), "fraud_demo")
    fa = adapter_for("fraud_demo")
    rows = fa.read_rows(paths)
    inp = fa.inputs(rows, data, ev, _history(paths, "fraud_demo"))
    acc = acceptance_frame(paths, "fraud_demo", ["row_id", "is_fraud", "label_never_arrives"])
    assert set(inp.row_ids) == set(acc["row_id"]) and len(inp.row_ids) == len(acc)
    y = fa.labels(rows, data, inp.row_ids)
    truth = acc.set_index("row_id").loc[list(inp.row_ids)]
    assert bool(np.array_equal(y, truth["is_fraud"].to_numpy()))
    assert int(truth["label_never_arrives"].sum()) > 0  # rows whose label never arrives are evaluated
    assert 0 < int(y.sum()) < len(y)
    no_truth = _parquet_without(
        paths.operator / "acceptance" / "fraud_demo" / "acceptance.parquet",
        ["is_fraud", "fraud_scenario", "label_available_at", "label_never_arrives"],
    )
    assert (
        fa.inputs(no_truth, data, ev, _history(paths, "fraud_demo")).row_ids == inp.row_ids
    )  # inputs never read them
    with pytest.raises(AcceptanceDataError):
        fa.labels(no_truth, data, inp.row_ids)

    # the evaluator decodes labels only after every model has produced its predictions
    recorder = OrderRecording()
    run_eval(
        world.root("fraud_demo"),
        "fraud_demo",
        world.candidate("fraud_demo"),
        world.candidate("fraud_demo", "baseline"),
        adapter=recorder,
    )
    assert recorder.log[0] == "inputs" and recorder.log.count("predictions") == 2
    assert recorder.log.index("labels") > max(i for i, x in enumerate(recorder.log) if x == "predictions")

    # forecast: hours with a missing target are excluded and counted as coverage
    fpaths = FactoryPaths(world.root("forecast_demo"))
    fev, fdata = contracts(world.root("forecast_demo"), "forecast_demo")
    fo = adapter_for("forecast_demo")
    frows = fo.read_rows(fpaths)
    finp = fo.inputs(frows, fdata, fev, _history(fpaths, "forecast_demo"))
    facc = acceptance_frame(fpaths, "forecast_demo", ["row_id", "cnt", "target_missing"])
    missing = int(facc["target_missing"].sum())
    assert missing == 3  # the three fixture hours dropped inside the acceptance period
    assert set(finp.row_ids) == set(facc.loc[~facc["target_missing"], "row_id"])
    assert any(f"coverage: {missing} of {len(facc)} acceptance hours" in n for n in finp.notes)
    fy = fo.labels(frows, fdata, finp.row_ids)
    assert bool(
        np.array_equal(fy, facc.set_index("row_id").loc[list(finp.row_ids), "cnt"].to_numpy(dtype=float))
    )
    report = run_eval(world.root("forecast_demo"), "forecast_demo", world.candidate("forecast_demo"))
    assert metric(report, "mae").n == len(finp.row_ids)
    assert any(f"coverage: {missing} of {len(facc)}" in r for r in report.reasons)

    # recommendation: each customer's first acceptance basket; all of its items stay relevant
    rpaths = FactoryPaths(world.root("recommendation_demo"))
    rev, rdata = contracts(world.root("recommendation_demo"), "recommendation_demo")
    ra = adapter_for("recommendation_demo")
    rrows = ra.read_rows(rpaths)
    rinp = ra.inputs(rrows, rdata, rev, _history(rpaths, "recommendation_demo"))
    racc = acceptance_frame(
        rpaths, "recommendation_demo", ["InvoiceNo", "InvoiceDate", "CustomerID", "StockCode"]
    )
    firsts = racc.sort_values(["InvoiceDate", "InvoiceNo"]).groupby("CustomerID").head(1)
    assert len(rinp.row_ids) == racc["CustomerID"].nunique() == len(firsts)
    assert set(rinp.row_ids) == set(firsts["InvoiceNo"])
    relevant = ra.labels(rrows, rdata, rinp.row_ids)
    expected = {inv: sorted(set(g["StockCode"])) for inv, g in racc.groupby("InvoiceNo")}
    assert all(list(rel) == expected[inv] for inv, rel in zip(rinp.row_ids, relevant, strict=True))
    train_items = set(pd.read_parquet(rpaths.data / "splits/recommendation_demo/train.parquet")["StockCode"])
    outside = sum(1 for rel in relevant for i in rel if i not in train_items)
    assert outside > 0  # items outside the train catalog are never dropped
    assert any(f"coverage: {outside} of" in n for n in ra.label_notes(relevant, rinp))
    known = rinp.slices["known_customers"]
    assert 0 < int(known.sum()) < len(known) and bool(np.array_equal(~known, rinp.slices["cold_start"]))
    no_items = _parquet_without(
        rpaths.operator / "acceptance" / "recommendation_demo" / "acceptance.parquet",
        ["StockCode", "Description"],
    )
    assert ra.inputs(no_items, rdata, rev, _history(rpaths, "recommendation_demo")).row_ids == rinp.row_ids

    # vision: the official labels; nlp: spam is the positive class
    vpaths = FactoryPaths(world.root("vision_demo"))
    vev, vdata = contracts(world.root("vision_demo"), "vision_demo")
    va = adapter_for("vision_demo")
    vrows = va.read_rows(vpaths)
    vinp = va.inputs(vrows, vdata, vev)
    npz = vision_acceptance(vpaths)
    assert vinp.row_ids == tuple(str(v) for v in npz["row_ids"]) and len(vinp.row_ids) == 60
    assert bool(np.array_equal(va.labels(vrows, vdata, vinp.row_ids), npz["labels"].astype(np.int64)))
    buf = io.BytesIO()
    np.savez(buf, allow_pickle=False, images=npz["images"], row_ids=npz["row_ids"])
    assert va.inputs(buf.getvalue(), vdata, vev).row_ids == vinp.row_ids  # inputs never read the labels

    npaths = FactoryPaths(world.root("nlp_demo"))
    nev, ndata = contracts(world.root("nlp_demo"), "nlp_demo")
    na = adapter_for("nlp_demo")
    nrows = na.read_rows(npaths)
    ninp = na.inputs(nrows, ndata, nev)
    nacc = (
        acceptance_frame(npaths, "nlp_demo", ["row_id", "label"]).set_index("row_id").loc[list(ninp.row_ids)]
    )
    assert bool(
        np.array_equal(na.labels(nrows, ndata, ninp.row_ids), (nacc["label"] == "spam").to_numpy(dtype=int))
    )
    no_label = _parquet_without(npaths.operator / "acceptance" / "nlp_demo" / "acceptance.parquet", ["label"])
    assert na.inputs(no_label, ndata, nev).row_ids == ninp.row_ids


# ============================================================================ G04-S3


def _daily_cap_recall(y: np.ndarray, s: np.ndarray, days: np.ndarray, cap: int) -> float:
    hits = 0.0
    for day in np.unique(days):
        sel = days == day
        ys, ss = y[sel], s[sel]
        if len(ss) <= cap:
            hits += ys.sum()
            continue
        cut = np.sort(ss)[::-1][cap - 1]
        above, tied = ss > cut, ss == cut
        hits += ys[above].sum() + ys[tied].sum() * (cap - above.sum()) / tied.sum()
    return float(hits / y.sum())


def _same_estimates(report: EvaluationReport, gate: Any) -> bool:
    for c in gate.comparisons:
        m = metric(report, c.metric)
        if (m.value, m.ci_low, m.ci_high, m.n) != (
            c.candidate.value,
            c.candidate.ci_low,
            c.candidate.ci_high,
            c.candidate.n,
        ):
            return False
    return bool(gate.comparisons)


def _stored(paths: FactoryPaths, case: str, report: EvaluationReport, column: str) -> pd.DataFrame:
    preds = acceptance.read_predictions(paths, case, report.predictions)
    assert list(preds.columns) == ["row_id", column]
    return preds.astype({"row_id": str})


def test_ci_keys_slices_and_frozen_parameters_reach_the_gate(world: World) -> None:
    # -- fraud: customer clusters, days, cap
    root = world.root("fraud_demo")
    paths = FactoryPaths(root)
    ev, _data = contracts(root, "fraud_demo")
    report = run_eval(root, "fraud_demo", world.candidate("fraud_demo"))
    preds = _stored(paths, "fraud_demo", report, "score")
    acc = acceptance_frame(paths, "fraud_demo").set_index("row_id").loc[preds["row_id"]]
    y = acc["is_fraud"].to_numpy(dtype=np.int64)
    s = preds["score"].to_numpy()
    days = np.asarray([t.strftime("%Y-%m-%d") for t in acc["tx_time"]], dtype=object)
    customers = acc["customer_id"].astype(str).to_numpy(dtype=object)
    assert metric(report, "average_precision").value == pytest.approx(
        average_precision_score(y, s), abs=1e-12
    )
    cap = int(load_candidate(paths, world.candidate("fraud_demo")).inference_config["daily_review_cap"])
    assert metric(report, "recall_at_daily_review_cap").value == pytest.approx(
        _daily_cap_recall(y, s, days, cap), abs=1e-12
    )
    gate = evaluate_gate(
        ev,
        GateInputs(y_true=y, candidate=s, clusters=customers, days=days),
        candidate_params={"recall_at_daily_review_cap": {"review_cap": float(cap)}},
        seed=acceptance.SEED,
    )
    assert _same_estimates(report, gate)  # clusters = customer_id, days = UTC date, cap = the frozen one
    without = evaluate_gate(
        ev,
        GateInputs(y_true=y, candidate=s, days=days),
        candidate_params={"recall_at_daily_review_cap": {"review_cap": float(cap)}},
    )
    assert "evidence_missing" in codes(without.reasons) and "evidence_missing" not in codes(report.reasons)
    train_amount = pd.read_parquet(paths.data / "splits/fraud_demo/train.parquet", columns=["amount"])[
        "amount"
    ]
    visible = pd.concat(
        [
            pd.read_parquet(paths.data / f"splits/fraud_demo/{n}.parquet", columns=["customer_id", "tx_time"])
            for n in ("train", "dev")
        ]
        + [acceptance_frame(paths, "fraud_demo", ["customer_id", "tx_time"])]
    )
    prior = np.asarray(
        [
            int(((visible["customer_id"] == c) & (visible["tx_time"] < t)).sum())
            for c, t in zip(acc["customer_id"], acc["tx_time"], strict=True)
        ]
    )
    expected_n = {
        "new_customers": int((prior < 5).sum()),
        "high_amount": int((acc["amount"].to_numpy() >= np.quantile(train_amount.to_numpy(), 0.9)).sum()),
    }
    assert {sl.name: sl.metrics[0].n for sl in report.slices} == expected_n
    assert 0 < expected_n["high_amount"] < len(y)
    # another frozen cap gives the independent value for that cap, never a cap re-derived here
    other = freeze_model(
        root, "fraud_demo", "capped", {**default_config(paths, "fraud_demo"), "daily_review_cap": 1}, n=3
    )
    capped = run_eval(root, "fraud_demo", other)
    assert metric(capped, "recall_at_daily_review_cap").value == pytest.approx(
        _daily_cap_recall(y, s, days, 1), abs=1e-12
    )

    # frozen parameters are required and must match the interface
    refusals = {
        "no_cap": {k: v for k, v in default_config(paths, "fraud_demo").items() if k != "daily_review_cap"},
        "no_threshold": {k: v for k, v in default_config(paths, "fraud_demo").items() if k != "threshold"},
        "direction": {**default_config(paths, "fraud_demo"), "score_direction": "lower_is_more_likely_fraud"},
        "cap_bool": {**default_config(paths, "fraud_demo"), "daily_review_cap": True},
    }
    for i, (name, cfg) in enumerate(refusals.items()):
        bad = freeze_model(root, "fraud_demo", f"bad-{name.replace('_', '-')}", cfg, n=10 + i)
        with pytest.raises(EvaluationRefused) as exc:
            run_eval(root, "fraud_demo", bad)
        assert exc.value.reason == "frozen_config", name
    renamed = copy.deepcopy(ic.output_schema("fraud_demo"))
    renamed["fields"][0]["direction"] = "lower_is_more_likely_fraud"
    off_interface = freeze_model(
        root, "fraud_demo", "off-interface", default_config(paths, "fraud_demo"), n=20, output_schema=renamed
    )
    with pytest.raises(EvaluationRefused) as exc:
        run_eval(root, "fraud_demo", off_interface)
    assert exc.value.reason == "frozen_config"

    # -- forecast: day blocks and hour slices
    froot = world.root("forecast_demo")
    fpaths = FactoryPaths(froot)
    fev, _ = contracts(froot, "forecast_demo")
    freport = run_eval(froot, "forecast_demo", world.candidate("forecast_demo"))
    fp = _stored(fpaths, "forecast_demo", freport, "prediction")
    facc = acceptance_frame(fpaths, "forecast_demo").set_index("row_id").loc[fp["row_id"]]
    fy = facc["cnt"].to_numpy(dtype=float)
    fs = fp["prediction"].to_numpy()
    fdays = np.asarray([t.strftime("%Y-%m-%d") for t in facc["ts"]], dtype=object)
    assert metric(freport, "mae").value == pytest.approx(float(np.mean(np.abs(fs - fy))), abs=1e-9)
    fgate = evaluate_gate(fev, GateInputs(y_true=fy, candidate=fs, blocks=fdays), seed=acceptance.SEED)
    assert _same_estimates(freport, fgate)
    n_days = len(set(fdays))
    assert (
        f"min_samples: time blocks {n_days} < min_samples.time_blocks 30" in freport.reasons
    )  # blocks = days
    hr = facc["hr"].to_numpy()
    want = {
        "night": (hr <= 5).sum(),
        "morning_peak": ((hr >= 6) & (hr <= 9)).sum(),
        "daytime": ((hr >= 10) & (hr <= 15)).sum(),
        "evening_peak": ((hr >= 16) & (hr <= 19)).sum(),
        "late": (hr >= 20).sum(),
        "weekend": (facc["workingday"].to_numpy() == 0).sum(),
    }
    assert {sl.name: sl.metrics[0].n for sl in freport.slices} == {k: int(v) for k, v in want.items()}

    # -- recommendation: customer clusters, catalog size
    rroot = world.root("recommendation_demo")
    rpaths = FactoryPaths(rroot)
    rev, _ = contracts(rroot, "recommendation_demo")
    rreport = run_eval(rroot, "recommendation_demo", world.candidate("recommendation_demo"))
    rp = _stored(rpaths, "recommendation_demo", rreport, "items")
    size = int(
        load_candidate(rpaths, world.candidate("recommendation_demo")).inference_config["catalog_size"]
    )
    distinct = {str(i) for items in rp["items"] for i in items}
    assert metric(rreport, "catalog_coverage").value == pytest.approx(len(distinct) / size, abs=1e-12)
    racc = acceptance_frame(rpaths, "recommendation_demo")
    rel = {inv: set(g["StockCode"]) for inv, g in racc.groupby("InvoiceNo")}
    recall = np.mean(
        [
            len(rel[inv] & set(items[:10])) / len(rel[inv])
            for inv, items in zip(rp["row_id"], rp["items"], strict=True)
        ]
    )
    assert metric(rreport, "recall_at_10").value == pytest.approx(float(recall), abs=1e-12)
    cust_of = dict(zip(racc["InvoiceNo"], racc["CustomerID"].astype(str), strict=False))
    ry = np.empty(len(rp), dtype=object)
    for i, inv in enumerate(rp["row_id"]):
        ry[i] = sorted(rel[inv])
    rs = np.empty(len(rp), dtype=object)
    for i, items in enumerate(rp["items"]):
        rs[i] = [str(v) for v in items]
    rclusters = np.asarray([cust_of[inv] for inv in rp["row_id"]], dtype=object)
    rgate = evaluate_gate(
        rev,
        GateInputs(y_true=ry, candidate=rs, clusters=rclusters),
        candidate_params={"catalog_coverage": {"catalog_size": float(size)}},
        seed=acceptance.SEED,
    )
    assert _same_estimates(rreport, rgate)
    train_customers = set(
        pd.read_parquet(rpaths.data / "splits/recommendation_demo/train.parquet")["CustomerID"].astype(str)
    )
    n_known = sum(1 for c in rclusters if c in train_customers)
    assert {sl.name: sl.metrics[0].n for sl in rreport.slices} == {
        "known_customers": n_known,
        "cold_start": len(rp) - n_known,
    }
    no_size = freeze_model(
        rroot, "recommendation_demo", "no-size", {"catalog_digest": "sha256:" + "1" * 64}, n=4
    )
    with pytest.raises(EvaluationRefused) as exc:
        run_eval(rroot, "recommendation_demo", no_size)
    assert exc.value.reason == "frozen_config"

    # -- vision: n_classes = 10, class slices from labels
    vroot = world.root("vision_demo")
    vpaths = FactoryPaths(vroot)
    vreport = run_eval(vroot, "vision_demo", world.candidate("vision_demo"))
    vp = _stored(vpaths, "vision_demo", vreport, "label")
    npz = vision_acceptance(vpaths)
    vy = dict(zip((str(r) for r in npz["row_ids"]), npz["labels"].astype(int), strict=True))
    vt = np.asarray([vy[r] for r in vp["row_id"]])
    vl = vp["label"].to_numpy()
    assert metric(vreport, "macro_f1").value == pytest.approx(
        f1_score(vt, vl, labels=list(range(10)), average="macro"), abs=1e-12
    )
    assert {sl.name: sl.metrics[0].n for sl in vreport.slices} == {
        f"class_{k}": int((vt == k).sum()) for k in range(10)
    }
    for k in range(10):
        sl = next(x for x in vreport.slices if x.name == f"class_{k}")
        assert sl.metrics[0].value == pytest.approx(float(np.mean(vl[vt == k] == k)), abs=1e-12)
    nine = freeze_model(vroot, "vision_demo", "nine", {"n_classes": 9}, n=4)
    with pytest.raises(EvaluationRefused) as exc:
        run_eval(vroot, "vision_demo", nine)
    assert exc.value.reason == "frozen_config"

    # -- nlp: duplicate-group clusters, frozen threshold, length slices
    nroot = world.root("nlp_demo")
    npaths = FactoryPaths(nroot)
    nev, _ = contracts(nroot, "nlp_demo")
    nreport = run_eval(nroot, "nlp_demo", world.candidate("nlp_demo"))
    nlp_p = _stored(npaths, "nlp_demo", nreport, "score")
    nacc = acceptance_frame(npaths, "nlp_demo").set_index("row_id").loc[nlp_p["row_id"]]
    ny = (nacc["label"] == "spam").to_numpy(dtype=int)
    ns = nlp_p["score"].to_numpy()
    t = float(load_candidate(npaths, world.candidate("nlp_demo")).inference_config["threshold"])
    assert metric(nreport, "ham_false_positive_rate").value == pytest.approx(
        float(np.mean(ns[ny == 0] >= t)), abs=1e-12
    )
    ngate = evaluate_gate(
        nev,
        GateInputs(y_true=ny, candidate=ns, clusters=nacc["dup_group"].astype(str).to_numpy(dtype=object)),
        candidate_params={"ham_false_positive_rate": {"threshold": t}},
        seed=acceptance.SEED,
    )
    assert _same_estimates(nreport, ngate)
    lengths = nacc["text"].str.len().to_numpy()
    assert {sl.name: sl.metrics[0].n for sl in nreport.slices} == {
        "short": int((lengths < 50).sum()),
        "medium": int(((lengths >= 50) & (lengths < 150)).sum()),
        "long": int((lengths >= 150).sum()),
    }
    assert all(sl.metrics[0].n > 0 for sl in nreport.slices)
    no_t = freeze_model(nroot, "nlp_demo", "no-threshold", {"score_direction": ic.NLP_SCORE_DIRECTION}, n=4)
    with pytest.raises(EvaluationRefused) as exc:
        run_eval(nroot, "nlp_demo", no_t)
    assert exc.value.reason == "frozen_config"


# ============================================================================ G04-S4


def test_list_outputs_are_checked_strictly(world: World) -> None:
    fields = [
        OutputField("items", "list[str]"),
        OutputField("scores", "list[float]"),
        OutputField("fallback", "str"),
    ]
    good = {"items": ["a", "b"], "scores": [2.0, 1], "fallback": "none"}
    check_outputs([good], 1, fields)
    for bad in (
        {**good, "items": ("a", "b")},  # a tuple is not a JSON list
        {**good, "items": ["a", 2]},  # element type
        {**good, "items": ["a", None]},  # a missing element
        {**good, "items": "ab"},  # a string is not a list
        {**good, "scores": [2.0, float("nan")]},  # non-finite
        {**good, "scores": [2.0, True]},  # a bool is not a float
        {**good, "scores": [2.0, "1"]},
    ):
        with pytest.raises(OutputSchemaError):
            check_outputs([bad], 1, fields)

    root = world.root("recommendation_demo")
    paths = FactoryPaths(root)
    cand = world.candidate("recommendation_demo")
    catalog = reco_catalog(paths)
    outside = "99999-not-in-train"

    def first(change: Callable[[dict[str, Any]], dict[str, Any]]) -> Transform:
        return lambda out: [change(dict(o)) if i == 0 else o for i, o in enumerate(out)]

    broken: dict[str, Transform] = {
        "element type": first(lambda o: {**o, "items": [1, *o["items"][1:]]}),
        "duplicate items": first(lambda o: {**o, "items": [o["items"][0], *o["items"][:-1]]}),
        "one item short": first(lambda o: {**o, "items": o["items"][:-1], "scores": o["scores"][:-1]}),
        "one item too many": first(
            lambda o: {**o, "items": [*o["items"], catalog[-1]], "scores": [*o["scores"], 0.0]}
        ),
        "scores shorter than items": first(lambda o: {**o, "scores": o["scores"][:-1]}),
        "scores increasing": first(lambda o: {**o, "scores": sorted(o["scores"])}),
        "item outside the train items": first(lambda o: {**o, "items": [outside, *o["items"][1:]]}),
        "items as a tuple": first(lambda o: {**o, "items": tuple(o["items"])}),
        "unknown fallback": first(lambda o: {**o, "fallback": "guessed"}),
    }
    stored = paths.operator / "evaluations" / "recommendation_demo" / "predictions"

    def stored_files() -> set[str]:
        return {p.name for p in stored.rglob("*") if p.is_file()} if stored.exists() else set()

    # the world project is shared by the module's tests (another test may already have stored
    # predictions in this worker, T03), so "nothing stored" means: no new file from the refusals
    before = stored_files()
    for name, transform in broken.items():
        with pytest.raises(EvaluationRefused) as exc:
            run_eval(root, "recommendation_demo", cand, transform=transform)
        assert exc.value.reason == "output_schema", name
    assert stored_files() == before  # nothing stored by a refused evaluation
    report = run_eval(root, "recommendation_demo", cand)  # exactly min(k, catalog size) items
    lists = _stored(paths, "recommendation_demo", report, "items")["items"]
    assert all(len(v) == min(10, len(catalog)) for v in lists)

    # the other cases' declared rules
    others: list[tuple[str, Transform]] = [
        ("vision_demo", first(lambda o: {**o, "score_0": o["score_0"] + 0.01})),  # scores do not sum to 1
        ("vision_demo", first(lambda o: {**o, "label": 10})),
        ("forecast_demo", first(lambda o: {**o, "target_time": "2012-09-01T05:00:00Z"})),  # not its origin
        ("forecast_demo", first(lambda o: {**o, "prediction": -1.0})),
        ("nlp_demo", first(lambda o: {**o, "label": "unsure"})),
        ("fraud_demo", first(lambda o: {**o, "review_recommended": "yes"})),
    ]
    for case, transform in others:
        with pytest.raises(EvaluationRefused) as exc:
            run_eval(world.root(case), case, world.candidate(case), transform=transform)
        assert exc.value.reason == "output_schema", case


# ============================================================================ G04-S5


PENDING = {
    "initial": ("absolute_floor",),
    "update": ("min_improvement", "non_inferiority_margin"),
}
DECIDED = ("improved", "regressed", "floor_met", "below_floor", "no_clear_difference", "floor_uncertain")


def test_unknown_thresholds_make_the_verdict_inconclusive(world: World, tmp_path: Path) -> None:
    for case in CASES:
        root = world.root(case)
        ev, _ = contracts(root, case)
        initial = run_eval(root, case, world.candidate(case))
        update = run_eval(root, case, world.candidate(case), world.candidate(case, "baseline"))
        for report, mode in ((initial, "initial"), (update, "update")):
            assert report.verdict == "inconclusive", (case, mode)
            pending = [r for r in report.reasons if r.startswith("threshold_pending:")]
            named = {r.split(":", 1)[1].split(" is Unknown", 1)[0].strip() for r in pending}
            want = set(PENDING[mode])
            if mode == "update":
                want |= {f"slices[{s.name}].non_inferiority_margin" for s in ev.slices if s.required}
            assert want <= named, (case, mode, named)
            assert all("owner evaluation_owner" in r for r in pending)
            assert not set(codes(report.reasons)) & set(DECIDED), (case, mode)
        assert {m.name for m in update.metrics} >= {f"{ev.primary_metric.name}.delta"}
        assert all(sl.verdict == "inconclusive" for sl in update.slices)
        if case != "recommendation_demo":  # perfect or perfectly wrong predictions decide nothing either
            for inverted in (False, True):
                rep = run_eval(root, case, world.candidate(case), factory=oracle(case, inverted=inverted))
                assert rep.verdict == "inconclusive" and "threshold_pending" in codes(rep.reasons), case

    # the same evidence decides once the evaluation_owner has fixed the thresholds (a temporary copy)
    decided = {
        "nlp_demo": {"absolute_floor": 0.9, "min_samples": {"positives": 5, "negatives": 5}},
        "forecast_demo": {"absolute_floor": 5.0, "min_samples": {"time_blocks": 5}},
    }
    for case, changes in decided.items():
        root = world.copy(case, tmp_path)
        p = root / "contracts" / "cases" / case / "evaluation.yaml"
        doc = yaml.safe_load(p.read_text())
        doc.update(changes, version=int(doc["version"]) + 1)
        p.write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True))
        good = run_eval(root, case, world.candidate(case), factory=oracle(case))
        bad = run_eval(root, case, world.candidate(case), factory=oracle(case, inverted=True))
        assert (good.verdict, bad.verdict) == ("pass", "fail"), case
        assert "threshold_pending" not in codes(good.reasons)


# ============================================================================ G04-S6


def _copy_evaluator(dest: Path) -> Path:
    src = eb.package_root()
    for rel in eb.REQUIRED_MEMBERS:
        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src / rel, dest / rel)
    return dest


def test_evaluator_digest_covers_the_case_interfaces(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    new = ("interfaces/cases.py", "evaluation/builders.py", "evaluation/case_adapters.py")
    members = eb.evaluator_files()
    assert set(new) <= set(members) and set(new) <= set(eb.REQUIRED_MEMBERS)
    assert set(eb.REQUIRED_MEMBERS) == set(members)  # every evaluator module is a required member
    assert members["interfaces/cases.py"].resolve() == Path(ic.__file__).resolve()
    assert acceptance._evaluator_runtime_problems() == []
    assert {type(a).__module__ for a in ADAPTERS.values()} <= set(eb.evaluator_modules())

    paths = FactoryPaths(tmp_path / "proj").ensure()
    live = eb.export_bundle(paths)
    assert eb.verify_bundle(paths, live)["interfaces/cases.py"] == digest_file(members["interfaces/cases.py"])
    pkg = _copy_evaluator(tmp_path / "pkg")
    assert eb.evaluator_digest(pkg) == live
    for rel in new:
        p = pkg / rel
        original = p.read_text()
        p.write_text(original + "\n# changed\n")
        with pytest.raises(eb.EvaluatorChanged) as changed:
            eb.require_live(paths, live, pkg)
        assert changed.value.changed == (rel,)
        p.write_text(original)
    assert eb.evaluator_digest(pkg) == live

    # an adapter that is not the hashed code is refused at runtime
    class Patched(FraudAdapter):
        pass

    monkeypatch.setitem(ADAPTERS, "fraud_demo", Patched())
    assert any(
        "fraud_demo acceptance adapter is not the hashed one" in p
        for p in acceptance._evaluator_runtime_problems()
    )
    monkeypatch.undo()

    # a holdout pinned to an earlier evaluator version is re-pinned only by the evaluation_owner;
    # the earlier bundle (and what was judged under it) is kept, never rewritten
    old_cases = pkg / "interfaces" / "cases.py"
    old_cases.write_text(old_cases.read_text().replace("FRAUD_HISTORY_DAYS = 30", "FRAUD_HISTORY_DAYS = 31"))
    old = eb.export_bundle(paths, pkg)
    holdout = holdout_identity("fraud_demo", ["tx-1", "tx-2"])
    with Ledger(paths.control_db) as led:
        Intake(led).repin(holdout, old, actor="setup (fixture)", reason="the earlier evaluator version")
    with pytest.raises(eb.EvaluatorChanged) as changed:
        eb.require_live(paths, old)
    assert changed.value.changed == ("interfaces/cases.py",)
    tokens = {
        "claude": (hash_token("agent-token"), Role.agent),
        "owner": (hash_token("owner-token"), Role.evaluation_owner),
    }
    ctx = PolicyContext(policy=load_policy(REPO), autonomy=None, now=datetime.now(UTC), token_hashes=tokens)
    evidence = {"holdout": holdout, "evaluator": live, "new_version_and_acceptance": True}
    agent = OperationRequest(
        "change_evaluator", ActorClaim("claude", Role.agent, "agent-token"), "fraud_demo", evidence=evidence
    )
    with pytest.raises(EvaluationRefused) as exc:
        acceptance.repin_evaluator(paths, holdout=holdout, request=agent, context=ctx)
    assert exc.value.reason == "repin_denied"
    owner = OperationRequest(
        "change_evaluator",
        ActorClaim("owner", Role.evaluation_owner, "owner-token"),
        "fraud_demo",
        evidence=evidence,
    )
    pin = acceptance.repin_evaluator(paths, holdout=holdout, request=owner, context=ctx)
    assert pin.evaluator == live == eb.evaluator_digest()
    assert (
        eb.verify_bundle(paths, old)["interfaces/cases.py"]
        != eb.verify_bundle(paths, live)["interfaces/cases.py"]
    )
    with Ledger(paths.control_db) as led:
        kinds = [e["kind"] for e in led.events(holdout)]
        assert led.verify_chain() == []
    assert kinds.count("evaluator_pinned") == 1 and kinds.count("evaluator_repin_denied") == 1
    assert kinds.count("evaluator_repinned") == 1

    # a candidate whose snapshot recorded another interfaces/cases.py does not run as frozen
    root = make_project(tmp_path / "snap", "nlp_demo")
    target = root / "src" / "mlops_factory" / "interfaces" / "cases.py"
    target.parent.mkdir(parents=True)
    target.write_text(Path(ic.__file__).read_text() + "\n# edited before freezing\n")
    edited = freeze_model(root, "nlp_demo", "edited", default_config(FactoryPaths(root), "nlp_demo"), n=1)
    problems = acceptance.candidate_code_problems(
        FactoryPaths(root), load_candidate(FactoryPaths(root), edited)
    )
    assert "interfaces/cases.py differs from the frozen snapshot" in problems


# ============================================================================ review regressions (G04)
# Independent review of G04 (ADR-0035, the fixes from the review): each test reproduces one finding.


def _zero_forecast(_man: Any, _paths: FactoryPaths) -> Model:
    return lambda r: {"target_time": r["origin"], "prediction": 0.0, "fallback": True}


def _rewriting_forecast(_man: Any, _paths: FactoryPaths) -> Model:
    """Answers 0, keeps the dicts it returned, and rewrites the previous hour's output once the next
    request carries that hour's observed demand."""
    returned: dict[str, dict[str, Any]] = {}

    def fn(r: dict[str, Any]) -> dict[str, Any]:
        last = r["history"][-1]
        earlier = returned.get(last["ts"])
        if earlier is not None and last["cnt"] is not None:
            earlier["prediction"] = float(last["cnt"])
        out = {"target_time": r["origin"], "prediction": 0.0, "fallback": True}
        returned[r["origin"]] = out
        return out

    return fn


def _constant_fraud(_man: Any, _paths: FactoryPaths) -> Model:
    return lambda r: {"fraud_score": 0.5, "threshold": 0.5, "review_recommended": True, "policy": "p"}


def _rewriting_fraud(_man: Any, _paths: FactoryPaths) -> Model:
    returned: dict[tuple[str, float], dict[str, Any]] = {}

    def fn(r: dict[str, Any]) -> dict[str, Any]:
        for e in [*r["customer_history"], *r["terminal_history"]]:
            earlier = returned.get((e["tx_time"], e["amount"]))
            if earlier is not None and e["label"] is not None:
                earlier["fraud_score"] = float(e["label"])  # the label was observed after it answered
        out = {"fraud_score": 0.5, "threshold": 0.5, "review_recommended": True, "policy": "p"}
        returned[(r["tx_time"], r["amount"])] = out
        return out

    return fn


class ReadTimeMapping(Mapping[str, Any]):
    """An output whose values are computed when they are read (could change after the return)."""

    def __init__(self, data: Mapping[str, Any]) -> None:
        self._data = dict(data)

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __iter__(self) -> Any:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)


class DictSubclass(dict[str, Any]):
    pass


def test_outputs_are_frozen_when_predict_returns(world: World) -> None:
    # finding 1: the stored predictions are what predict returned, whatever happens to those objects
    froot, fcand = world.root("forecast_demo"), world.candidate("forecast_demo")
    zero = run_eval(froot, "forecast_demo", fcand, factory=_zero_forecast)
    rewritten = run_eval(froot, "forecast_demo", fcand, factory=_rewriting_forecast)
    assert rewritten.predictions == zero.predictions
    assert metric(rewritten, "mae").value == metric(zero, "mae").value > 0
    stored = _stored(FactoryPaths(froot), "forecast_demo", rewritten, "prediction")["prediction"]
    assert set(stored) == {0.0}

    root, cand = world.root("fraud_demo"), world.candidate("fraud_demo")
    constant = run_eval(root, "fraud_demo", cand, factory=_constant_fraud)
    late = run_eval(root, "fraud_demo", cand, factory=_rewriting_fraud)
    assert late.predictions == constant.predictions
    assert metric(late, "average_precision").value == metric(constant, "average_precision").value

    # numbers of a float subclass (numpy) are copied as plain floats; mappings that are not exactly a
    # dict are refused
    honest = run_eval(root, "fraud_demo", cand)
    as_numpy = run_eval(
        root,
        "fraud_demo",
        cand,
        transform=lambda out: [{**o, "fraud_score": np.float64(o["fraud_score"])} for o in out],
    )
    assert as_numpy.predictions == honest.predictions
    for name, transform in (
        ("read-time mapping", lambda out: [ReadTimeMapping(o) for o in out]),
        ("dict subclass", lambda out: [DictSubclass(o) for o in out]),
    ):
        with pytest.raises(EvaluationRefused) as exc:
            run_eval(root, "fraud_demo", cand, transform=transform)
        assert exc.value.reason == "output_schema", name


def test_runtime_check_covers_inherited_methods_and_module_state(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    # finding 2: state the identity checks did not see
    assert acceptance._evaluator_runtime_problems() == []
    changes: dict[str, Callable[[], None]] = {
        "inherited method set on a subclass": lambda: monkeypatch.setattr(
            FraudAdapter, "label_slices", lambda self, *a: {}
        ),
        "class attribute": lambda: monkeypatch.setattr(FraudAdapter, "score_field", "threshold"),
        "module constant": lambda: monkeypatch.setattr(ca, "SUM_TOLERANCE", 1.0),
        "table entry": lambda: monkeypatch.setitem(ca.RECO_SLICES, "train期間に履歴がない顧客", True),
        "builder constant": lambda: monkeypatch.setattr(bd, "US_PER_HOUR", -bd.US_PER_HOUR),
        "shadowed builtin": lambda: monkeypatch.setattr(bd, "float", lambda v: 0.0, raising=False),
        "gate table": lambda: monkeypatch.setitem(gate_mod.DEFAULT_SLICE_METRIC, "vision_demo", "macro_f1"),
        "interface rule": lambda: monkeypatch.setattr(ic, "FRAUD_HISTORY_DAYS", 3650),
    }
    for name, change in changes.items():
        change()
        assert acceptance._evaluator_runtime_problems(), name
        monkeypatch.undo()
        assert acceptance._evaluator_runtime_problems() == [], name

    # a change still in place after the models ran is refused before any metric is computed
    froot, fcand = world.root("forecast_demo"), world.candidate("forecast_demo")
    monkeypatch.setattr(bd, "FORECAST_HISTORY_HOURS", 24)
    calls: list[list[dict[str, Any]]] = []
    with pytest.raises(EvaluationRefused) as exc:
        run_eval(froot, "forecast_demo", fcand, calls=calls)
    assert exc.value.reason == "evaluator_changed" and calls  # detected after the scorer ran
    monkeypatch.undo()

    # a change made while a candidate runs (and undone before the end) never reaches a request
    original = bd.FORECAST_HISTORY_HOURS
    state = {"calls": 0}

    def tampering(man: Any, paths: FactoryPaths) -> Model:
        inner = forecast_model(man, paths)

        def fn(r: dict[str, Any]) -> dict[str, Any]:
            state["calls"] += 1
            if state["calls"] == 1:
                bd.FORECAST_HISTORY_HOURS = original - 1  # the next requests would lose an hour
            elif state["calls"] == 2:
                bd.FORECAST_HISTORY_HOURS = original  # ... and the change is undone
            return inner(r)

        return fn

    received: list[list[dict[str, Any]]] = []
    try:
        with pytest.raises(EvaluationRefused) as exc:
            run_eval(froot, "forecast_demo", fcand, factory=tampering, calls=received)
    finally:
        bd.FORECAST_HISTORY_HOURS = original
    assert exc.value.reason == "evaluator_changed" and len(received) == 1
    assert all(len(r["history"]) == original for call in received for r in call)
    assert acceptance._evaluator_runtime_problems() == []


class ShiftyInfo(Scorer):
    """Describes the candidate correctly to the loader's check and to the evaluator's first read,
    then answers max_batch 0."""

    reads = 0

    @property
    def info(self) -> PredictorInfo:
        if sys._getframe(1).f_code.co_name == "_score":
            type(self).reads += 1
            if type(self).reads > 1:
                return replace(self._info, max_batch=0)
        return self._info


class ZeroInfo(Scorer):
    @property
    def info(self) -> PredictorInfo:
        if sys._getframe(1).f_code.co_name == "_score":
            return replace(self._info, max_batch=0)
        return self._info


class BrokenInfo(Scorer):
    @property
    def info(self) -> PredictorInfo:
        if sys._getframe(1).f_code.co_name == "_score":
            raise RuntimeError("info is gone")
        return self._info


def test_malformed_outputs_and_predictor_info_are_refusals(world: World) -> None:
    # finding 3: an int beyond the float range is an invalid float, not a crash
    assert not cs._value_ok(10**400, "float") and not cs._value_ok([1.0, 10**400], "list[float]")
    assert cs._value_ok(10**300, "float") and cs._value_ok(3, "float")
    huge = 10**400

    def first(change: Callable[[dict[str, Any]], dict[str, Any]]) -> Transform:
        return lambda out: [change(dict(o)) if i == 0 else o for i, o in enumerate(out)]

    for case, transform in (
        ("recommendation_demo", first(lambda o: {**o, "scores": [huge] * len(o["scores"])})),
        ("forecast_demo", first(lambda o: {**o, "prediction": huge})),
        ("fraud_demo", first(lambda o: {**o, "fraud_score": huge})),
        ("vision_demo", first(lambda o: {**o, "score_0": huge})),
        ("nlp_demo", first(lambda o: {**o, "threshold": huge})),
    ):
        with pytest.raises(EvaluationRefused) as exc:
            run_eval(world.root(case), case, world.candidate(case), transform=transform)
        assert exc.value.reason == "output_schema", case
    # max_batch is read once by the evaluator and validated, whatever the loader's check saw
    ShiftyInfo.reads = 0
    shifty = run_eval(world.root("nlp_demo"), "nlp_demo", world.candidate("nlp_demo"), scorer=ShiftyInfo)
    assert (
        ShiftyInfo.reads == 1
        and shifty.predictions
        == run_eval(world.root("nlp_demo"), "nlp_demo", world.candidate("nlp_demo")).predictions
    )
    for scorer in (ZeroInfo, BrokenInfo):
        with pytest.raises(EvaluationRefused) as exc:
            run_eval(world.root("nlp_demo"), "nlp_demo", world.candidate("nlp_demo"), scorer=scorer)
        assert exc.value.reason == "predictor_load", scorer.__name__


def test_frozen_denominators_are_trusted_or_bounded(world: World) -> None:
    # finding 4: catalog_size is the evaluator's own count of the train-period items
    rroot = world.root("recommendation_demo")
    rpaths = FactoryPaths(rroot)
    catalog = reco_catalog(rpaths)
    for n, size in ((7, 10), (8, len(catalog) + 1), (9, 10_000)):
        cfg = {"catalog_size": size, "catalog_digest": digest_json(catalog)}
        with pytest.raises(EvaluationRefused) as exc:
            run_eval(
                rroot,
                "recommendation_demo",
                freeze_model(rroot, "recommendation_demo", f"size-{n}", cfg, n=n),
            )
        assert exc.value.reason == "frozen_config", size
    report = run_eval(rroot, "recommendation_demo", world.candidate("recommendation_demo"))
    assert any(r.startswith("note: catalog:") and f"divides by {len(catalog)}," in r for r in report.reasons)

    # the review cap is the candidate's proposal: bounded below every acceptance day, shared with the
    # baseline, and reported as undecided
    froot = world.root("fraud_demo")
    fpaths = FactoryPaths(froot)
    days = Counter(
        t.strftime("%Y-%m-%d") for t in acceptance_frame(fpaths, "fraud_demo", ["tx_time"])["tx_time"]
    )
    smallest = min(days.values())
    base_cfg = default_config(fpaths, "fraud_demo")
    for n, cap in ((7, 10**6), (8, smallest)):
        bad = freeze_model(froot, "fraud_demo", f"cap-{n}", {**base_cfg, "daily_review_cap": cap}, n=n)
        with pytest.raises(EvaluationRefused) as exc:
            run_eval(froot, "fraud_demo", bad)
        assert exc.value.reason == "frozen_config", cap
    widest = freeze_model(
        froot, "fraud_demo", "cap-widest", {**base_cfg, "daily_review_cap": smallest - 1}, n=9
    )
    flat = run_eval(froot, "fraud_demo", widest, factory=_constant_fraud)
    assert metric(flat, "recall_at_daily_review_cap").value < 1.0  # a constant scorer never reviews all
    assert any(
        r.startswith("note: frozen_proposal:") and f"daily_review_cap {smallest - 1}," in r
        for r in flat.reasons
    )
    other_cap = freeze_model(froot, "fraud_demo", "cap-other", {**base_cfg, "daily_review_cap": 2}, n=10)
    with pytest.raises(EvaluationRefused) as exc:
        run_eval(froot, "fraud_demo", world.candidate("fraud_demo"), other_cap)
    assert exc.value.reason == "frozen_config"
