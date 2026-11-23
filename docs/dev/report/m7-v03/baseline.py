"""READ-ONLY evidence script (V03): load the 4 real M5 vision / nlp candidates from `.factory/` and digest
what their Predictors predict for a fixed, made-up, deterministic batch (synthetic images, synthetic
neutral text). Nothing is written to `.factory/`; the output holds digests, counts and load statuses only.

usage: uv run --frozen python -I docs/dev/report/m7-v03/baseline.py OUT.json"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from mlops_factory.contracts.manifests import CandidateManifest
from mlops_factory.interfaces.predictor import PredictorLoadError, resolve_loader
from mlops_factory.lineage.freeze import bundle_object_digest
from mlops_factory.objects import object_dir
from mlops_factory.paths import FactoryPaths

root = Path(__file__).resolve().parents[4]  # the project root (docs/dev/report/m7-v03/baseline.py)
paths = FactoryPaths(root)
docdir = root / ".factory/lineage/docs/candidate-v1"
CASES = ("vision", "nlp")


def vision_records():
    from mlops_factory.cases.vision.builder import request_records

    rng = np.random.default_rng(20261121)
    imgs = rng.integers(0, 256, size=(11, 28, 28), dtype=np.uint8)
    imgs[0] = 0
    imgs[1] = 255
    yy, xx = np.mgrid[0:28, 0:28]
    imgs[2] = ((xx * 9 + yy * 4) % 256).astype(np.uint8)
    imgs[3] = ((xx + yy) % 2 * 255).astype(np.uint8)
    return request_records(imgs)


def nlp_records():
    words = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet"]
    rng = np.random.default_rng(20261121)
    out = []
    for i in range(10):
        n = 1 + (i * 7) % 40
        out.append({"text": " ".join(words[int(j)] for j in rng.integers(0, 10, size=n))})
    out.append({"text": "word " * 399})  # long: truncated by the tokenizer
    out.append({"text": "Zeta 12345 !!! ünïcödé"})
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
        status = "refused: " + str(exc)[:90]
    if pred is None:
        result[man.case + "/" + man.model_id] = {"candidate": man.content_digest(), "load_status": status}
        continue
    records = vision_records() if man.case == "vision" else nlp_records()
    pred.warmup()
    out = pred.predict(records)
    singles = [pred.predict([r])[0] for r in records]
    result[man.case + "/" + man.model_id] = {
        "candidate": man.content_digest(),
        "load_status": status,
        "n": len(records),
        "batch_digest": digest(out),
        "single_digest": digest(singles),
        "online_equals_batch": out == singles,
    }
Path(sys.argv[1]).write_text(json.dumps(result, indent=1, sort_keys=True))
print(json.dumps(result, indent=1, sort_keys=True))
