"""Temporary vision projects for tests and `make smoke CASE=vision` (U05).

The images are the synthetic look-alikes of `testing.fixtures.vision` (noise with a class-dependent
bright band: structure checks only, never performance evidence), written as the four IDX files of
the `fashion-mnist` asset and split by the real D02 code. The pretrained backbone is replaced by a
local *stand-in*: the same timm architecture (`mobilenetv3_small_100`) with seeded random weights,
saved as safetensors next to a copy of the model card's `config.json`, with its own manifest (kind
`fixture`, a revision derived from the weights' digest). Nothing is downloaded. Runs are recorded
to a local MLflow SQLite file.
"""

from __future__ import annotations

import functools
import gzip
import hashlib
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from mlops_factory.canonical import digest_file
from mlops_factory.contracts.manifests import DataManifest, FileEntry, SourceRef
from mlops_factory.data.build import build_case
from mlops_factory.paths import FactoryPaths
from mlops_factory.pipelines import stage
from mlops_factory.pipelines.runner import render
from mlops_factory.testing import fixtures
from mlops_factory.tracking.mlflow_adapter import MlflowTracking

ROOT = Path(__file__).resolve().parents[3]  # repository root (src layout)
CASE = "vision_demo"
N_TRAIN = 300  # official-train look-alikes (-> 270 train / 30 dev)
N_TEST = 40  # official-test look-alikes (acceptance, never read by the pipeline)
PKG = "src/mlops_factory/cases/vision_demo"
GENERIC = (
    "pyproject.toml",
    "uv.lock",
    "src/mlops_factory/pipelines/stage.py",
    "src/mlops_factory/data/validate.py",
)
STANDIN_SEED = 20261115
STANDIN_LICENSE = "generated-test-weights (this project, random init)"
# pretrained_cfg of timm/mobilenetv3_small_100.lamb_in1k (the fetched config.json), reproduced so
# that the stand-in has the same preprocessing as the real backbone
STANDIN_CONFIG: dict[str, Any] = {
    "architecture": "mobilenetv3_small_100",
    "num_classes": 1000,
    "num_features": 1024,
    "pretrained_cfg": {
        "tag": "lamb_in1k",
        "custom_load": False,
        "input_size": [3, 224, 224],
        "fixed_input_size": False,
        "interpolation": "bicubic",
        "crop_pct": 0.875,
        "crop_mode": "center",
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
        "num_classes": 1000,
        "pool_size": [7, 7],
        "first_conv": "conv_stem",
        "classifier": "classifier",
    },
}


def _idx_images(images: np.ndarray) -> bytes:
    n, r, c = images.shape
    head = b"".join(int(v).to_bytes(4, "big") for v in (2051, n, r, c))
    return gzip.compress(head + images.astype(np.uint8).tobytes(), mtime=0)


def _idx_labels(labels: np.ndarray) -> bytes:
    head = (2049).to_bytes(4, "big") + len(labels).to_bytes(4, "big")
    return gzip.compress(head + labels.astype(np.uint8).tobytes(), mtime=0)


@functools.lru_cache(maxsize=1)
def standin_weights() -> bytes:
    """Seeded random weights of the real architecture (incl. the 1000-class classifier), as safetensors."""
    import torch
    from safetensors.torch import save

    from mlops_factory.cases.vision_demo import BACKBONE_ARCH
    from mlops_factory.cases.vision_demo.transfer import _timm

    with torch.random.fork_rng(devices=[]):  # timm initialises from the global RNG; restored after
        torch.manual_seed(STANDIN_SEED)
        net = _timm().create_model(BACKBONE_ARCH, pretrained=False)
        tensors = {k: v.detach().contiguous().clone() for k, v in net.state_dict().items()}
    return bytes(save(tensors))


def write_standin_backbone(root: Path) -> DataManifest:
    from mlops_factory.cases.vision_demo import BACKBONE_ARCH, BACKBONE_ASSET

    paths = FactoryPaths(root).ensure()
    base = paths.models / BACKBONE_ARCH
    base.mkdir(parents=True, exist_ok=True)
    weights = standin_weights()
    (base / "model.safetensors").write_bytes(weights)
    (base / "config.json").write_text(json.dumps(STANDIN_CONFIG, indent=2) + "\n")
    (base / "README.md").write_text("Stand-in backbone for tests: random weights, not a pretrained model.\n")
    revision = hashlib.sha256(weights).hexdigest()[:40]
    man = DataManifest(
        schema_version="factory.manifest.data/v1",
        asset_id=BACKBONE_ASSET,
        kind="fixture",
        case=CASE,
        source=SourceRef(
            url=f"fixture://mlops_factory.testing.vision_demo/standin/tree/{revision}",
            license=STANDIN_LICENSE,
            publisher="mlops-factory",
            generator=f"timm.create_model({BACKBONE_ARCH}, pretrained=False)/seed={STANDIN_SEED}",
        ),
        files=[
            FileEntry(path=name, digest=digest_file(base / name), bytes=(base / name).stat().st_size)
            for name in ("README.md", "config.json", "model.safetensors")
        ],
        created_at=datetime(2026, 11, 15, tzinfo=UTC),
        notes=[
            f"revision {revision}",
            "random-init stand-in of the timm architecture: structure checks only",
        ],
    )
    (paths.data / "manifests").mkdir(parents=True, exist_ok=True)
    (paths.data / "manifests" / f"{BACKBONE_ASSET}.manifest.json").write_text(man.model_dump_json(indent=1))
    return man


def _project_files() -> list[str]:
    """The project files a temporary vision project needs: generic stage code, the adapter package
    and every non-runtime file the stages depend on (the stage code deps and the code digest)."""
    from mlops_factory.cases.vision_demo import STAGE_DEPS

    deps = {d for ds in STAGE_DEPS.values() for d in ds if not d.startswith((".factory/", "contracts/"))}
    package = {str(p.relative_to(ROOT)) for p in (ROOT / PKG).glob("*.py")}
    return sorted({*GENERIC, *package, *deps})


def make_project(
    base: Path,
    *,
    n_train: int = N_TRAIN,
    n_test: int = N_TEST,
    seed: int = fixtures.SEED,
    subset_size: int | None = None,
) -> Path:
    """A project root with fixture images as the `fashion-mnist` asset, its D02 split, the stand-in
    backbone asset and the rendered vision pipeline (`subset_size` overrides `train.subset.size`)."""
    import yaml

    from mlops_factory.cases.vision_demo import PARAMS

    root = base / "proj"
    for rel in _project_files():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / rel, root / rel)
    shutil.copytree(ROOT / "contracts" / "cases" / CASE, root / "contracts" / "cases" / CASE)
    paths = FactoryPaths(root).ensure()
    raw = paths.raw / "fashion-mnist"
    raw.mkdir(parents=True)
    xtr, ytr = fixtures.vision(n=n_train, seed=seed)
    xte, yte = fixtures.vision(n=n_test, seed=seed + 1)
    files = {
        "train-images-idx3-ubyte.gz": _idx_images(xtr),
        "train-labels-idx1-ubyte.gz": _idx_labels(ytr),
        "t10k-images-idx3-ubyte.gz": _idx_images(xte),
        "t10k-labels-idx1-ubyte.gz": _idx_labels(yte),
    }
    for name, data in files.items():
        (raw / name).write_bytes(data)
    man = DataManifest(
        schema_version="factory.manifest.data/v1",
        asset_id="fashion-mnist",
        kind="fixture",
        case=CASE,
        source=SourceRef(
            url="fixture://mlops_factory.testing.fixtures.vision",
            license="generated test data (this project)",
            publisher="mlops-factory",
            generator=f"fixtures.vision/n={n_train}+{n_test}/seed={seed}",
        ),
        files=[FileEntry(path=n, digest=digest_file(raw / n), bytes=(raw / n).stat().st_size) for n in files],
        created_at=datetime(2026, 11, 14, tzinfo=UTC),
    )
    (paths.data / "manifests").mkdir(parents=True, exist_ok=True)
    (paths.data / "manifests" / "fashion-mnist.manifest.json").write_text(man.model_dump_json(indent=1))
    build_case(root, CASE)
    write_standin_backbone(root)
    params_doc = yaml.safe_load(yaml.safe_dump(PARAMS))
    if subset_size is not None:
        params_doc["train"]["subset"]["size"] = int(subset_size)
    render(root, CASE, params_doc)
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


def train(
    root: Path, store: MlflowTracking, only: tuple[str, ...] | None = None
) -> dict[str, dict[str, Any]]:
    from mlops_factory.cases.vision_demo import pipeline as vp

    out: dict[str, dict[str, Any]] = vp.train(root, work(root), params(root), tracking=store, only=only)
    vp.predict_dev(root, work(root), params(root), only=only)
    return out


def run_smoke(base: Path) -> dict[str, Any]:
    """`make smoke CASE=vision`: fixture project -> validate/split/features -> train the three models
    on the same subset -> dev predictions -> freeze -> verified load through the serving loader ->
    predict built PNG requests, which must equal the dev prediction file. Structure check only: the
    images are synthetic and the backbone is a random stand-in, never performance evidence."""
    import pandas as pd

    from mlops_factory.cases.vision_demo import MODELS
    from mlops_factory.cases.vision_demo.builder import request_records
    from mlops_factory.cases.vision_demo.candidate import freeze_candidate
    from mlops_factory.cases.vision_demo.data import load_split
    from mlops_factory.serving.loader import load_predictor

    root = make_project(base, n_train=200, n_test=20)
    stage_inputs(root)
    store = local_store(root)
    docs = train(root, store)
    paths = FactoryPaths(root)
    dev = load_split(work(root) / "features" / "dev.npz")
    records = request_records(dev.images)
    out: dict[str, Any] = {
        "case": CASE,
        "data": "synthetic fixture images and a random stand-in backbone (not performance evidence)",
        "subset_rows": docs["baseline"]["subset"]["rows"],
        "models": {},
    }
    for model in MODELS:
        fc = freeze_candidate(root, model, store, request_id="req-smoke", budget_reservation_id="res-smoke")
        loaded = load_predictor(paths, fc.digest)
        preds = loaded.predictor.predict(records)
        if len(preds) != len(records) or loaded.predictor.predict(records) != preds:
            raise RuntimeError(f"{model}: predictions are not one-per-record and deterministic")
        file = pd.read_parquet(work(root) / "predictions" / model / "dev.parquet")
        if pd.DataFrame(preds).to_dict("list") != file.drop(columns=["row_id"]).to_dict("list"):
            raise RuntimeError(
                f"{model}: the Predictor on built requests differs from the dev prediction file"
            )
        if docs[model]["subset"]["rows_digest"] != docs["baseline"]["subset"]["rows_digest"]:
            raise RuntimeError(f"{model}: trained on another subset than the baseline")
        out["models"][model] = {
            "mlflow_run_id": docs[model]["mlflow_run_id"],
            "candidate": fc.digest,
            "model_version": fc.manifest.run.mlflow_model_version,
            "predicted": len(preds),
            "matches_dev_predictions": True,
        }
    return out
