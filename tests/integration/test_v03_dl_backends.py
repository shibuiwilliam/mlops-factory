"""V03-S1, S2 and S3 end to end: the vision and NLP Predictors through the torch / onnxruntime backends.

Hermetic: toy candidates are built here with the cases' own fit/serialize functions and written as R02
bundles by hand (no .factory, no MLflow, no DVC, no network). The tiny encoder is the project's stand-in
(`testing.nlp.write_stand_in_encoder`); nothing is downloaded and no real image or text is used.

S1  a candidate WITHOUT a backend record (M5 `candidate.v1`) and a v2 candidate that records exactly the
    `legacy` identity are served by the legacy path and predict EXACTLY what the untouched model code
    computes (the reference below is built from the in-memory models, not from the new code); the legacy
    path never resolves a backend. When the real frozen M5 candidates are in `.factory/` they are loaded
    read-only and their prediction digests must equal the ones recorded BEFORE this task's first edit.
S2  the torch backend gives exactly the legacy numbers; the ONNX conversion of the small CNN agrees with
    its source within the tolerance the backend defines, with the same labels, and the numbers are
    recorded as measurements (fresh processes: latency percentiles and RSS); the ONNX Predictors never
    import torch (a fresh process runs the whole Predictor path).
S3  the refusals hold end to end: custom op, external data, pickle, a model the record does not name, a
    backend a case does not serve, an architecture that cannot run without torch, no silent fallback.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import platform
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mlops_factory import caseids
from mlops_factory.backends import onnx_backend as ob
from mlops_factory.backends import registry
from mlops_factory.backends import torch_backend as tb
from mlops_factory.backends.registry import BackendMismatch, BackendUnavailable
from mlops_factory.canonical import canonical_bytes, digest_bytes, digest_json
from mlops_factory.cases.nlp_demo import LABEL_RULE as NLP_LABEL_RULE
from mlops_factory.cases.nlp_demo import SCORE_DIRECTION, tfidf
from mlops_factory.cases.nlp_demo import minilm as nlp_minilm
from mlops_factory.cases.nlp_demo import predictor as nlp_p
from mlops_factory.cases.nlp_demo import text as tx
from mlops_factory.cases.nlp_demo.encoder import (
    ENCODER_FILES,
    ENCODER_VERSION,
    WEIGHTS,
    Encoder,
)
from mlops_factory.cases.vision_demo import LABEL_RULE as VISION_LABEL_RULE
from mlops_factory.cases.vision_demo import N_CLASSES, cnn, transfer
from mlops_factory.cases.vision_demo import predictor as vision_p
from mlops_factory.cases.vision_demo.artifacts import json_bytes
from mlops_factory.cases.vision_demo.builder import request_records
from mlops_factory.cases.vision_demo.models import model_doc
from mlops_factory.cases.vision_demo.preprocess import (
    mobilenet_spec,
    pixels_spec,
    pixels_tensor,
    spec_digest,
)
from mlops_factory.cases.vision_demo.runtime import CHUNK, chunked_logits, seeded_init, softmax_rows
from mlops_factory.contracts.manifests import CandidateManifest, CandidateManifestV2
from mlops_factory.interfaces.predictor import InvalidInput, PredictorLoadError, resolve_loader
from mlops_factory.lineage.docs import doc_bytes
from mlops_factory.testing.examples import D2, T0, D
from mlops_factory.testing.nlp_demo import write_stand_in_encoder
from mlops_factory.testing.vision_demo import STANDIN_CONFIG

ON_ARM64 = platform.machine().lower() == "arm64"
needs_arm64 = pytest.mark.skipif(not ON_ARM64, reason="onnxruntime is arm64-only (registry host check)")
ROOT = Path(__file__).resolve().parents[2]
LEGACY_RECORD = {"kind": "legacy", "library": "mlops-factory", "version": "m5-legacy", "format": "legacy"}
Records = list[dict[str, Any]]


@pytest.fixture(autouse=True)
def lite_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FACTORY_PROFILE", "lite")
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)


# --------------------------------------------------------------------------------------------------
# toy candidates and R02 bundles written by hand


@dataclass
class Toy:
    case: str
    model_id: str
    files: dict[str, bytes]
    inference_config: dict[str, Any]
    records: Records
    expected: list[dict[str, Any]]
    schemas: tuple[dict[str, Any], dict[str, Any]]
    transforms: list[dict[str, Any]] = field(default_factory=list)
    loaders: dict[str, str] = field(default_factory=dict)


_LOADER = {".safetensors": "safetensors", ".json": "json", ".skops": "skops", ".onnx": "json"}
# `ModelArtifact.loader` has no "onnx" yet (C03/M02 widen it): the ONNX file is listed with the stand-in
# loader "json"; the backend reads it by name and checks its digest and structure.


def manifest_dict(toy: Toy) -> dict[str, Any]:
    artifacts = [
        {
            "path": path,
            "digest": digest_bytes(data),
            "loader": toy.loaders.get(path, _LOADER[Path(path).suffix]),
            "trusted_types": [],
        }
        for path, data in sorted(toy.files.items())
    ]
    return {
        "case": toy.case,
        "model_id": toy.model_id,
        "source_snapshot": D,
        "git_head": None,
        "uv_lock": D,
        "contracts": {"business": D, "data": D, "experiment": D},
        "data_manifest": D,
        "split_manifest": D2,
        "transforms": toy.transforms,
        "artifacts": artifacts,
        "input_schema": digest_json(toy.schemas[0]),
        "output_schema": digest_json(toy.schemas[1]),
        "run": {"job_id": "job-1", "trial_key": "trial-1", "mlflow_run_id": "abc", "mlflow_model_version": 1},
        "environment": {"python": "3.12.9", "platform": "macOS-27", "machine": "arm64", "device": "cpu"},
        "inference_config": toy.inference_config,
        "seed": 0,
        "created_at": T0,
    }


def manifest_v1(toy: Toy) -> CandidateManifest:
    return CandidateManifest.model_validate(
        {**manifest_dict(toy), "schema_version": "factory.candidate/v1", "dvc_lock": None}
    )


def manifest_v2(toy: Toy, backend: dict[str, str]) -> CandidateManifestV2:
    return CandidateManifestV2.model_validate(
        {
            **manifest_dict(toy),
            "schema_version": "factory.candidate/v2",
            "inference_backend": backend,
            "pipeline": {
                "engine": "temporal",
                "workflow_id": "wf-1",
                "stage_cache_keys": {"train": D},
                "code_digest": D,
            },
        }
    )


def write_bundle(root: Path, toy: Toy, manifest: CandidateManifest | CandidateManifestV2) -> Path:
    bundle = root / f"{toy.case}-{toy.model_id}-{len(list(root.iterdir()))}"
    (bundle / "schema").mkdir(parents=True)
    (bundle / "candidate.json").write_bytes(doc_bytes(manifest))
    (bundle / "schema" / "input.json").write_bytes(canonical_bytes(toy.schemas[0]))
    (bundle / "schema" / "output.json").write_bytes(canonical_bytes(toy.schemas[1]))
    for path, data in toy.files.items():
        target = bundle / "artifacts" / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    return bundle


def digest_of(outputs: Any) -> str:
    return (
        "sha256:" + hashlib.sha256(json.dumps(outputs, sort_keys=True, allow_nan=False).encode()).hexdigest()
    )


def record_of(backend: Any) -> dict[str, str]:
    i = backend.info
    return {"kind": i.kind, "library": i.library, "version": i.version, "format": i.format}


def torch_record() -> dict[str, str]:
    return record_of(tb.TorchBackend())


def onnx_record() -> dict[str, str]:
    return record_of(ob.OnnxBackend())


# ---- vision

PIXELS = pixels_spec(0.286, 0.353, {"rows": 1})
SYNTHETIC_SEED = 20261121


def synthetic_images(n: int = 11) -> np.ndarray:
    rng = np.random.default_rng(SYNTHETIC_SEED)
    imgs = rng.integers(0, 256, size=(n, 28, 28), dtype=np.uint8)
    imgs[0], imgs[1] = 0, 255
    yy, xx = np.mgrid[0:28, 0:28]
    imgs[2] = ((xx * 9 + yy * 4) % 256).astype(np.uint8)
    return imgs


def vision_toy(model_id: str = "small-cnn", channels: Sequence[int] = (3, 4), seed: int = 0) -> Toy:
    import torch

    from mlops_factory.cases.vision_demo.preprocess import check_spec

    images = synthetic_images()
    common = {
        "n_classes": N_CLASSES,
        "label_rule": VISION_LABEL_RULE,
        "chunk_size": CHUNK,
        "torch_threads": 2,
    }
    if model_id == "small-cnn":
        spec = PIXELS
        net = cnn.build(channels)
        seeded_init(net, torch.Generator().manual_seed(seed))
        net.eval()
        meta = {"part": "cnn", "preprocess_digest": spec_digest(spec)}
        files = {"model/model.safetensors": cnn.to_bytes(net, meta)}
        doc = model_doc(model_id, spec, threads=2, architecture={"channels": list(channels)})
        probs = softmax_rows(chunked_logits(net, lambda x: pixels_tensor(x, spec), images, 2))
        transforms = [
            {
                "name": "vision-pixels",
                "version": spec["version"],
                "code_digest": D,
                "params_digest": spec_digest(spec),
            }
        ]
        extra: dict[str, Any] = {}
    else:  # mobilenetv3-transfer with the project's stand-in backbone (random weights, the real architecture)
        import timm
        from safetensors.torch import save as save_tensors

        from mlops_factory.cases.vision_demo.preprocess import mobilenet_tensor

        spec = mobilenet_spec(STANDIN_CONFIG, "mobilenetv3_small_100")
        torch.manual_seed(seed)
        backbone_net = timm.create_model("mobilenetv3_small_100", pretrained=False, num_classes=0)
        backbone = bytes(save_tensors(dict(backbone_net.state_dict())))
        bdigest = digest_bytes(backbone)
        head_net = torch.nn.Linear(transfer.output_features(backbone_net), N_CLASSES)
        meta = {"part": "head", "preprocess_digest": spec_digest(spec), "backbone_weights_digest": bdigest}
        head = transfer.head_bytes(head_net, meta)
        files = {"model/backbone.safetensors": backbone, "model/head.safetensors": head}
        doc = model_doc(
            model_id,
            spec,
            threads=2,
            architecture={
                "backbone": "mobilenetv3_small_100",
                "backbone_weights_digest": bdigest,
                "num_features": transfer.output_features(backbone_net),
            },
        )
        net_t, _ = transfer.build_backbone(backbone, transfer.output_features(backbone_net))
        head_t, _ = transfer.load_head(head, transfer.output_features(backbone_net))
        images = images[:3]
        probs = softmax_rows(
            chunked_logits(
                transfer.TransferNet(net_t, head_t), lambda x: mobilenet_tensor(x, spec), images, 2
            )
        )
        transforms = [
            {
                "name": "vision-mobilenet",
                "version": spec["version"],
                "code_digest": D,
                "params_digest": spec_digest(spec),
            },
            {
                "name": "backbone.mobilenetv3_small_100",
                "version": "rev-1",
                "code_digest": D,
                "params_digest": bdigest,
            },
        ]
        extra = {
            "backbone_weights_digest": bdigest,
            "backbone_revision": "rev-1",
            "backbone_architecture": "mobilenetv3_small_100",
        }
    check_spec(spec)
    files["transform/preprocess.json"] = json_bytes(spec)
    files["config/model.json"] = json_bytes(doc)
    expected = [
        {"label": int(np.argmax(p)), **{f"score_{k}": float(p[k]) for k in range(N_CLASSES)}} for p in probs
    ]
    return Toy(
        case="vision_demo",
        model_id=model_id,
        files=files,
        inference_config={
            **common,
            "preprocess_version": spec["version"],
            "preprocess_digest": spec_digest(spec),
            **extra,
        },
        records=request_records(images),
        expected=expected,
        schemas=(vision_p.INPUT_SCHEMA, vision_p.OUTPUT_SCHEMA),
        transforms=transforms,
    )


def onnx_vision_toy(base: Toy, net_bytes: bytes | None = None) -> tuple[Toy, bytes]:
    """The small-CNN toy plus the ONNX file converted from its safetensors, recorded by digest."""
    from mlops_factory.cases.vision_demo.cnn import load as cnn_load

    weights = base.files["model/model.safetensors"]
    shapes = tb._safetensors_shapes(weights)
    net, _meta = cnn_load(weights, [shapes["0.weight"][0], shapes["3.weight"][0]])
    probe = np.random.default_rng(3).normal(size=(24, 1, 28, 28)).astype("float32")
    data, report = tb.convert_small_cnn(net, probe, threads=1)
    onnx = net_bytes if net_bytes is not None else data
    toy = Toy(
        **{
            **base.__dict__,
            "files": {**base.files, "model/model.onnx": onnx},
            "inference_config": {**base.inference_config, vision_p.ONNX_SOURCE_KEY: digest_bytes(weights)},
        }
    )
    assert report.max_abs_diff <= report.atol
    return toy, data


# ---- nlp

NLP_WORDS = ["alpha", "bravo", "charlie", "delta", "echo", "free", "prize", "call", "now", "later"]


def nlp_texts(n: int = 12) -> list[str]:
    rng = np.random.default_rng(SYNTHETIC_SEED)
    out = [
        " ".join(NLP_WORDS[int(j)] for j in rng.integers(0, len(NLP_WORDS), size=1 + (i * 5) % 30))
        for i in range(n)
    ]
    out[3] = "word " * 150  # beyond the 64-token limit of the stand-in encoder: truncated
    return out


def nlp_threshold_doc(t: float) -> bytes:
    return bytes(canonical_bytes({"threshold": t}))


def nlp_toy(model_id: str, tmp: Path) -> tuple[Toy, Path]:
    texts = nlp_texts()
    threshold = 0.5
    spec = tx.spec(model_id)
    files: dict[str, bytes] = {
        "transform/preprocess.json": canonical_bytes(spec),
        "config/threshold.json": nlp_threshold_doc(threshold),
    }
    config: dict[str, Any] = {
        "threshold": threshold,
        "score_direction": SCORE_DIRECTION,
        "label_rule": NLP_LABEL_RULE,
    }
    enc_dir = tmp / f"encoder-{model_id}"
    rng = np.random.default_rng(1)
    if model_id == "tfidf-logreg":
        corpus = [
            "free prize call now",
            "alpha bravo charlie",
            "call now free",
            "delta echo later",
            "prize now",
        ] * 4
        y = np.asarray([1, 0, 1, 0, 1] * 4)
        pipe = tfidf.fit(
            corpus,
            y,
            [f"g{i}" for i in range(len(corpus))],
            seed=0,
            params={"min_groups": 1, "n_features": 1024},
        )
        files["model/model.skops"] = tfidf.to_bytes(pipe)
        scores = tfidf.score(tfidf.loads(files["model/model.skops"]), texts)
    else:
        encoder_files = write_stand_in_encoder(enc_dir)
        listed = {rel: encoder_files[rel] for rel in ENCODER_FILES}
        doc = {
            "version": ENCODER_VERSION,
            "asset_id": "standin",
            "manifest_digest": D,
            "source_url": "fixture://standin",
            "revision": None,
            "license": None,
            "files": listed,
            "weights_digest": listed[WEIGHTS],
            "max_seq_length": 64,
            "dim": 16,
            "max_position_embeddings": 128,
            "model_default_max_seq_length": 64,
            "pooling": "mean",
            "normalize": "l2",
            "forward": "one_text_per_pass",
            "torch_threads": 1,
            "device": "cpu",
            "frozen": True,
        }
        files["transform/encoder.json"] = canonical_bytes(doc)
        for rel in ENCODER_FILES:
            files[f"model/encoder/{rel}"] = (enc_dir / rel).read_bytes()
        reference_encoder = Encoder(enc_dir, doc)
        x = rng.normal(size=(24, 16))
        head = nlp_minilm.fit(x, np.asarray([0, 1] * 12), seed=0, params={"C": 1.0})
        files["model/model.skops"] = nlp_minilm.to_bytes(head)
        scores = nlp_minilm.score(
            nlp_minilm.loads(files["model/model.skops"], dim=16), reference_encoder.encode(texts)
        )
        config.update({"encoder_weights_digest": listed[WEIGHTS], "max_seq_length": 64})
    expected = [
        {"spam_score": float(s), "threshold": threshold, "label": "spam" if s >= threshold else "ham"}
        for s in scores
    ]
    toy = Toy(
        case="nlp_demo",
        model_id=model_id,
        files=files,
        inference_config=config,
        records=[{"text": t} for t in texts],
        expected=expected,
        schemas=(nlp_p.INPUT_SCHEMA, nlp_p.OUTPUT_SCHEMA),
        loaders={"transform/encoder.json": "json"},
    )
    return toy, enc_dir


# ---- loading


def load_pred(case: str, bundle: Path, manifest: CandidateManifest | CandidateManifestV2) -> Any:
    return resolve_loader(case)(bundle, manifest)


def no_backend_allowed(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*a: Any, **k: Any) -> Any:
        raise AssertionError("the legacy path resolved a backend")

    for module in (vision_p, nlp_p):
        monkeypatch.setattr(module, "open_backend", refuse)


@pytest.fixture(scope="module")
def cnn_toy() -> Toy:
    return vision_toy("small-cnn")


@pytest.fixture(scope="module")
def mobilenet_toy() -> Toy:
    return vision_toy("mobilenetv3-transfer")


@pytest.fixture(scope="module")
def nlp_toys(tmp_path_factory: pytest.TempPathFactory) -> dict[str, tuple[Toy, Path]]:
    base = tmp_path_factory.mktemp("nlp-toys")
    return {m: nlp_toy(m, base) for m in ("tfidf-logreg", "minilm-logreg")}


# --------------------------------------------------------------------------------------------------
# S1


@pytest.mark.parametrize("which", ["cnn", "mobilenet", "tfidf-logreg", "minilm-logreg"])
def test_s1_legacy_candidates_predict_exactly_what_the_untouched_code_computes(
    which: str,
    cnn_toy: Toy,
    mobilenet_toy: Toy,
    nlp_toys: dict[str, tuple[Toy, Path]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    toy = {"cnn": cnn_toy, "mobilenet": mobilenet_toy}.get(which) or nlp_toys[which][0]
    no_backend_allowed(monkeypatch)
    assert len(toy.expected) == len(toy.records) > 2
    for man in (manifest_v1(toy), manifest_v2(toy, LEGACY_RECORD)):
        pred = load_pred(toy.case, write_bundle(tmp_path, toy, man), man)
        assert pred.info.candidate == man.content_digest()
        pred.warmup()
        out = pred.predict(toy.records)
        assert out == toy.expected  # exact float equality, not "close"
        assert digest_of(out) == digest_of(toy.expected)
        assert [pred.predict([r])[0] for r in toy.records] == out  # online == batch
        assert [
            row for i in range(0, len(toy.records), 5) for row in pred.predict(toy.records[i : i + 5])
        ] == out


@pytest.mark.parametrize("which", ["cnn", "minilm-logreg"])
def test_s1_a_wrong_legacy_record_is_refused(
    which: str, cnn_toy: Toy, nlp_toys: dict[str, tuple[Toy, Path]], tmp_path: Path
) -> None:
    toy = cnn_toy if which == "cnn" else nlp_toys[which][0]
    for wrong in ({**LEGACY_RECORD, "version": "other"}, {**LEGACY_RECORD, "library": "somebody-else"}):
        man = manifest_v2(toy, wrong)
        with pytest.raises(BackendMismatch):
            load_pred(toy.case, write_bundle(tmp_path, toy, man), man)


def test_pixels_input_equals_the_torch_normalisation_for_every_pixel_value() -> None:
    """The ONNX path normalises in NumPy because it must not import torch: it has to be the torch values."""
    values = np.arange(256, dtype=np.uint8)
    images = np.stack([np.roll(np.tile(values, 4)[:784], k).reshape(28, 28) for k in range(256)])
    rng = np.random.default_rng(0)
    specs = [PIXELS] + [
        pixels_spec(float(rng.uniform(0.05, 0.7)), float(rng.uniform(0.05, 0.5)), {}) for _ in range(40)
    ]
    for spec in specs:
        want = pixels_tensor(images, spec).numpy()
        got = vision_p.pixels_input(images, spec)
        assert got.dtype == np.float32 and got.shape == want.shape
        assert np.array_equal(got, want)


# the prediction digests of the REAL frozen M5 candidates, recorded before this task's first edit
# (scratch script docs: the inputs are synthetic images and neutral words generated below)
REAL_BEFORE = {
    "vision/linear-pixels": "sha256:c3a31d26c803fee792348c27c782a5f8ba5fc0a99710197de101f81769b98ee5",
    "vision/small-cnn": "sha256:6f72f3e456d0fecd7e17b380db124153868c764d3d9579a2a08b5d90bbbc4d11",
    "nlp/minilm-logreg": "sha256:c087c326f175de496f07d735d0cb847c283498c5861dcad1e6d9a608be8b93c1",
    "nlp/tfidf-logreg": "sha256:3c451e49aa30bb81448f945783d6ef95de33f820b2a8b26d4b1bc5b1c4ac7859",
}


def real_vision_records() -> Records:
    rng = np.random.default_rng(20261121)
    imgs = rng.integers(0, 256, size=(11, 28, 28), dtype=np.uint8)
    imgs[0] = 0
    imgs[1] = 255
    yy, xx = np.mgrid[0:28, 0:28]
    imgs[2] = ((xx * 9 + yy * 4) % 256).astype(np.uint8)
    imgs[3] = ((xx + yy) % 2 * 255).astype(np.uint8)
    return list(request_records(imgs))


def real_nlp_records() -> Records:
    words = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet"]
    rng = np.random.default_rng(20261121)
    out = [
        {"text": " ".join(words[int(j)] for j in rng.integers(0, 10, size=1 + (i * 7) % 40))}
        for i in range(10)
    ]
    out.append({"text": "word " * 399})
    out.append({"text": "Zeta 12345 !!! ünïcödé"})
    return out


def test_s1_the_real_frozen_m5_candidates_predict_what_they_predicted_before() -> None:
    docdir = ROOT / ".factory" / "lineage" / "docs" / "candidate-v1"
    if not docdir.is_dir():
        pytest.skip("the real M5 candidates (.factory/) are not in this checkout")
    from mlops_factory.lineage.freeze import bundle_object_digest
    from mlops_factory.objects import object_dir
    from mlops_factory.paths import FactoryPaths

    paths = FactoryPaths(ROOT)
    seen: dict[str, str] = {}
    refused: list[str] = []
    for p in sorted(docdir.glob("*.json")):
        doc = json.loads(p.read_text())
        # these records were written before the switch to `<case>_demo` and are never rewritten: they name
        # the old id, and the code that serves them is the code of the same case under its id now
        if caseids.canonical(doc["case"]) not in ("vision_demo", "nlp_demo"):
            continue
        man = CandidateManifest.model_validate(doc)
        case = caseids.active(man.case)
        bundle = object_dir(paths.objects, bundle_object_digest(man))
        if not bundle.is_dir():
            pytest.skip("a real M5 bundle is missing from .factory/")
        assert getattr(man, "inference_backend", None) is None  # the M5 candidates record no backend
        if caseids.is_legacy_name(man.case):
            # ADR-0086: a candidate frozen before the switch names the old id and is not served under the
            # new one (it has to be frozen again); the refusal is part of the behaviour, not silenced
            with pytest.raises(PredictorLoadError, match=f"candidate is for case {man.case}, not {case}"):
                load_pred(case, bundle, man)
            refused.append(f"{man.case}/{man.model_id}")
            continue
        pred = load_pred(case, bundle, man)
        records = real_vision_records() if case == "vision_demo" else real_nlp_records()
        pred.warmup()
        out = pred.predict(records)
        assert [pred.predict([r])[0] for r in records] == out
        seen[f"{caseids.legacy_name(man.case)}/{man.model_id}"] = digest_of(out)
    assert seen == {k: REAL_BEFORE[k] for k in seen}  # every candidate that can still be served is unchanged
    # ADR-0086 (accepted by the requester): a candidate frozen under an old id is refused, and has to be frozen
    # again; its predictions cannot be compared. Every real candidate is either compared above or refused.
    assert set(seen) | set(refused) == set(REAL_BEFORE)
    assert set(seen).isdisjoint(refused)
