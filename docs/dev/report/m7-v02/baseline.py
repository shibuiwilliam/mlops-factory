"""READ-ONLY evidence script (V02): load the 8 real M5 candidates (anomaly, fraud, forecast,
recommendation x 2 models each) from `.factory/` and digest what their Predictors predict for a fixed,
made-up, deterministic input batch. Nothing is written to `.factory/`; the output holds digests, counts and
load statuses only (no input records, no predictions).

usage: uv run --frozen python -I docs/dev/report/m7-v02/baseline.py OUT.json
Run it before and after a change and compare the two files (see README.md)."""

import hashlib
import json
import sys
from datetime import UTC
from pathlib import Path

from mlops_factory.contracts.manifests import CandidateManifest
from mlops_factory.interfaces.predictor import PredictorLoadError, resolve_loader
from mlops_factory.lineage.freeze import bundle_object_digest
from mlops_factory.objects import object_dir
from mlops_factory.paths import FactoryPaths

root = Path(__file__).resolve().parents[4]  # the project root (docs/dev/report/m7-v02/baseline.py)
paths = FactoryPaths(root)
docdir = root / ".factory/lineage/docs/candidate-v1"
CASES = ("anomaly", "fraud", "forecast", "recommendation")


def anomaly_records():
    from mlops_factory.cases.anomaly import features as ft

    out = []
    for i in range(14):
        r = dict(ft.EXAMPLE_RECORD)
        r["Type"] = ("L", "M", "H")[i % 3]
        for j, c in enumerate(ft.NUMERIC_COLUMNS):
            r[c] = float(ft.EXAMPLE_RECORD[c]) * (0.6 + 0.07 * ((i * 5 + j * 3) % 11))
        out.append(r)
    r = dict(ft.EXAMPLE_RECORD)
    r["Torque [Nm]"] = 1.0e12
    out.append(r)
    r = dict(ft.EXAMPLE_RECORD)
    r["Torque [Nm]"] = -1.0e12
    out.append(r)
    return out


def fraud_records():
    from datetime import datetime, timedelta

    from mlops_factory.cases.fraud import features as ft

    out = []
    base = datetime(2026, 1, 31, 12, tzinfo=UTC)
    for i in range(12):
        r = json.loads(json.dumps(ft.EXAMPLE_RECORD))
        t = base + timedelta(hours=i)
        r["tx_time"] = t.strftime("%Y-%m-%dT%H:%M:%S.000000Z")
        r["amount"] = [5.0, 42.5, 120.0, 999.0, 15000.0, 0.0][i % 6] + i * 0.25
        r["customer_history"][0]["amount"] = 10.0 + 13 * i
        r["terminal_history"][1]["amount"] = 3.0 + 41 * i
        if i % 4 == 3:
            r["customer_history"] = []
        if i % 5 == 4:
            r["terminal_history"] = []
        out.append(r)
    return out


def forecast_records():
    from mlops_factory.cases.forecast.predictor import _example_record

    out = []
    base = _example_record()
    for i in range(8):
        r = json.loads(json.dumps(base))
        for k, e in enumerate(r["history"]):
            e["cnt"] = float(20 + ((k * 7 + i * 13) % 250))
            e["temp"] = round(0.2 + ((k + i) % 7) / 10, 3)
        if i % 3 == 2:
            for e in r["history"][::5]:
                e["cnt"] = None
        if i == 5:  # lag 168 unobserved -> fallback path
            for e in r["history"]:
                e["cnt"] = None
        out.append(r)
    return out


def reco_records(pred):
    cat = pred.catalog
    out = []
    ts = [f"2010-11-{d + 1:02d}T10:00:00.000000Z" for d in range(10)]
    for i in range(10):
        hist = []
        for j in range(1 + i % 4):
            hist.append(
                {
                    "invoice_no": f"I{i:02d}{j:02d}",
                    "invoice_date": ts[j * 2],
                    "stock_code": cat[(i * 37 + j * 11) % len(cat)],
                    "quantity": 1 + (i + j) % 5,
                    "unit_price": 1.5 + j,
                }
            )
        out.append(
            {
                "customer_id": None if i == 7 else f"cust-{i}",
                "country": None,
                "as_of": "2011-01-01T00:00:00.000000Z",
                "k": 5 + (i % 6) * 3,
                "history": [] if i in (3, 7, 9) else hist,
            }
        )
    return out


def digest(obj):
    return "sha256:" + hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


result = {}
for p in sorted(docdir.glob("*.json")):
    doc = json.loads(p.read_text())
    if doc["case"] not in CASES:
        continue
    man = CandidateManifest.model_validate(doc)
    bundle = object_dir(paths.objects, bundle_object_digest(man))
    status = "loaded"
    pred = None
    try:
        pred = resolve_loader(man.case)(bundle, man)
    except PredictorLoadError as exc:
        status = "refused: " + str(exc)[:70]
    if pred is None and man.case == "recommendation":
        # the loader refuses these M5 candidates for a reason that predates V02 (code digest); build the
        # predictor from the real model file directly (read-only) to compare the ranking code
        from mlops_factory.cases.recommendation.models import load_ranker
        from mlops_factory.cases.recommendation.predictor import RecommendationPredictor
        from mlops_factory.interfaces.predictor import PredictorInfo

        ranker = load_ranker(man.model_id, bundle / "artifacts" / "model" / "model.npz")
        info = PredictorInfo(
            case="recommendation",
            candidate=man.content_digest(),
            model_id=man.model_id,
            model_version=1,
            input_schema=man.input_schema,
            output_schema=man.output_schema,
            preprocess_version="x",
            max_batch=256,
        )
        pred = RecommendationPredictor(info, ranker)
        status += " | direct"
    assert pred is not None, status
    recs = {"anomaly": anomaly_records, "fraud": fraud_records, "forecast": forecast_records}.get(man.case)
    records = recs() if recs else reco_records(pred)
    pred.warmup()
    out = pred.predict(records)
    chunks = [pred.predict([r])[0] for r in records]
    result[man.case + "/" + man.model_id] = {
        "candidate": man.content_digest(),
        "load_status": status,
        "n": len(records),
        "batch_digest": digest(out),
        "single_digest": digest(chunks),
        "online_equals_batch": out == chunks,
    }
Path(sys.argv[1]).write_text(json.dumps(result, indent=1, sort_keys=True))
print(json.dumps(result, indent=1, sort_keys=True))
