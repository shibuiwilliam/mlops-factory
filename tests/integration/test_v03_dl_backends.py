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
    if refused:
        pytest.skip(
            f"the real M5 candidates {sorted(refused)} name the old case id and are refused under the new "
            "one (ADR-0086, accepted by the requester: freeze them again); their predictions cannot be "
            "compared"
        )
    assert seen == REAL_BEFORE


# --------------------------------------------------------------------------------------------------
# S2: the torch backend gives the legacy numbers; v2 records are checked against what loaded


def v2_check(toy: Toy, backend: dict[str, str], tmp_path: Path) -> tuple[Any, Any, CandidateManifestV2]:
    man = manifest_v2(toy, backend)
    bundle = write_bundle(tmp_path, toy, man)
    return load_pred(toy.case, bundle, man), bundle, man


def backend_of(pred: Any) -> Any:
    scorer = pred._scorer
    return scorer._backend if hasattr(scorer, "_backend") else scorer.encoder._backend


def test_s2_vision_small_cnn_torch_backend_equals_the_legacy_numbers(
    cnn_toy: Toy, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pred, _bundle, man = v2_check(cnn_toy, torch_record(), tmp_path)
    backend = backend_of(pred)
    calls: list[int] = []
    inner = backend.predict

    def counting(b: Any) -> Any:
        calls.append(1)
        return inner(b)

    backend.predict = counting
    out = pred.predict(cnn_toy.records)
    assert calls  # the request really went through the backend
    assert out == cnn_toy.expected and digest_of(out) == digest_of(cnn_toy.expected)
    assert [pred.predict([r])[0] for r in cnn_toy.records] == out
    info = backend.info
    assert (info.kind, info.format, info.threads) == ("torch", "safetensors", 2)
    assert {
        "kind": info.kind,
        "library": info.library,
        "version": info.version,
        "format": info.format,
    } == man.inference_backend.model_dump()
    # an invalid request is rejected by the Predictor before the backend sees it
    n = len(calls)
    with pytest.raises(InvalidInput):
        pred.predict([{"image_png": "not-base64-png"}])
    assert len(calls) == n


def test_s2_vision_mobilenet_torch_backend_equals_the_legacy_numbers(
    mobilenet_toy: Toy, tmp_path: Path
) -> None:
    pred, _bundle, _man = v2_check(mobilenet_toy, torch_record(), tmp_path)
    out = pred.predict(mobilenet_toy.records)
    assert out == mobilenet_toy.expected
    assert pred.predict(mobilenet_toy.records[:1]) == out[:1]


def test_s2_nlp_minilm_torch_backend_equals_the_legacy_numbers(
    nlp_toys: dict[str, tuple[Toy, Path]], tmp_path: Path
) -> None:
    toy = nlp_toys["minilm-logreg"][0]
    pred, _bundle, _man = v2_check(toy, torch_record(), tmp_path)
    out = pred.predict(toy.records)
    assert out == toy.expected  # the same weights and operations: exactly the legacy scores
    assert [pred.predict([r])[0] for r in toy.records] == out
    assert pred.truncated(toy.records)[3] is True  # the tokenizer truncates the long text at the frozen limit
    assert not any(pred.truncated(toy.records[:3]))


def test_s2_a_record_that_differs_from_the_loaded_backend_is_refused(cnn_toy: Toy, tmp_path: Path) -> None:
    for change in ({"version": "0.0.0"}, {"library": "pytorch"}):
        man = manifest_v2(cnn_toy, {**torch_record(), **change})
        with pytest.raises(BackendMismatch):
            load_pred("vision_demo", write_bundle(tmp_path, cnn_toy, man), man)


# --------------------------------------------------------------------------------------------------
# S2: the ONNX conversion of the small CNN: parity within tolerance, measured latency and RSS

MEASURE = r"""
import json, os, sys, time
from pathlib import Path
import numpy as np, psutil
backend, bundle, onnx_file = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
proc = psutil.Process()
x = np.random.default_rng(0).normal(size=(1, 1, 28, 28)).astype("float32")
if backend == "torch":
    from mlops_factory.backends import torch_backend
    b = torch_backend.TorchBackend()
    b.load(bundle, threads=1)
else:
    from mlops_factory.backends import onnx_backend
    b = onnx_backend.OnnxBackend()
    b.load_bytes(onnx_file.read_bytes(), threads=1)
b.warmup()
for _ in range(10):
    b.predict(x)
lat = []
for _ in range(120):
    t = time.perf_counter(); b.predict(x); lat.append((time.perf_counter() - t) * 1000)
print(json.dumps({"backend": backend, "calls": 120, "p50_ms": float(np.percentile(lat, 50)),
                  "p95_ms": float(np.percentile(lat, 95)), "rss_mib": proc.memory_info().rss / 2**20,
                  "torch_imported": "torch" in sys.modules}))
"""


def run_python(code: str, *args: str) -> dict[str, Any]:
    env = {**os.environ, "FACTORY_PROFILE": "lite", "FACTORY_NO_NETWORK": "1"}
    env.pop("OMP_NUM_THREADS", None)
    proc = subprocess.run(
        [sys.executable, "-I", "-c", code, *args],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-500:]
    out: dict[str, Any] = json.loads(proc.stdout.strip().splitlines()[-1])
    return out


@needs_arm64
def test_s2_the_conversion_agrees_within_tolerance_and_latency_and_rss_are_recorded(
    cnn_toy: Toy, tmp_path: Path
) -> None:
    _toy, onnx_bytes = onnx_vision_toy(cnn_toy)
    weights = cnn_toy.files["model/model.safetensors"]
    shapes = tb._safetensors_shapes(weights)
    net, _ = cnn.load(weights, [shapes["0.weight"][0], shapes["3.weight"][0]])
    probe = np.random.default_rng(11).normal(size=(40, 1, 28, 28)).astype("float32")
    data, report = tb.convert_small_cnn(net, probe, threads=1)
    assert data == onnx_bytes  # the export is deterministic
    assert report.family == "cnn" and report.n == 40 and report.label_agreement == 1.0
    assert report.atol == tb.PARITY_ATOL["cnn"] == 1e-4
    assert (
        0.0 < report.max_abs_diff <= report.atol
    )  # measured, nonzero (float32 vs float32 graph), inside the bound
    assert report.onnx_bytes == len(data)

    # the check is not vacuous: a tighter bound than the measured difference fails, and so does another model
    with pytest.raises(registry.ParityError):
        tb.convert_small_cnn(net, probe, atol=report.max_abs_diff / 4, threads=1)
    # same labels are required on top of the float bound: a huge atol cannot hide a changed label
    with pytest.raises(registry.ParityError, match="labels"):
        tb.check_conversion("cnn", data, lambda a: -_torch_logits(net, a), probe, atol=1e6, threads=1)
    other = vision_toy("small-cnn", seed=5)
    other_net, _ = cnn.load(other.files["model/model.safetensors"], [3, 4])
    with pytest.raises(registry.ParityError):
        tb.check_conversion("cnn", data, lambda a: _torch_logits(other_net, a), probe, threads=1)

    # measurements, in fresh processes: latency percentiles and RSS for both backends
    bundle = write_bundle(tmp_path, cnn_toy, manifest_v1(cnn_toy))
    onnx_file = tmp_path / "model.onnx"
    onnx_file.write_bytes(data)
    rows = {b: run_python(MEASURE, b, str(bundle), str(onnx_file)) for b in ("torch", "onnx")}
    (tmp_path / "measurements.json").write_text(json.dumps(rows, indent=1, sort_keys=True))
    for b, row in rows.items():
        assert row["backend"] == b and row["calls"] == 120
        assert 0 < row["p50_ms"] <= row["p95_ms"] < 5000
        assert 20 < row["rss_mib"] < 4096
    assert rows["torch"]["torch_imported"] is True
    assert rows["onnx"]["torch_imported"] is False  # the ONNX serving path does not need torch
    assert (
        rows["onnx"]["rss_mib"] < rows["torch"]["rss_mib"]
    )  # torch itself costs memory (a ~3x gap, not noise)


def _torch_logits(net: Any, batch: Any) -> np.ndarray:
    import torch

    x = np.asarray(batch)
    out = np.empty((x.shape[0], N_CLASSES), dtype=np.float64)
    with torch.inference_mode():
        for start in range(0, x.shape[0], CHUNK):
            part = x[start : start + CHUNK]
            k = part.shape[0]
            if k < CHUNK:
                part = np.concatenate([part, np.zeros((CHUNK - k, *x.shape[1:]), dtype=np.float32)])
            out[start : start + k] = net(torch.from_numpy(part))[:k].to(torch.float64).numpy()
    return out


def test_s2_without_the_onnx_package_the_exporter_says_so_instead_of_skipping() -> None:
    """torch.onnx.export needs `onnx`, which is not a locked dependency. The conversion of MobileNet and
    MiniLM therefore reports `ConversionUnavailable` in this environment; it never returns a model."""
    try:
        import onnx  # noqa: F401
    except ImportError:
        import torch

        with pytest.raises(tb.ConversionUnavailable, match="onnx"):
            tb.convert_with_exporter(
                torch.nn.Linear(2, 2), torch.zeros(1, 2), input_name="x", output_name="y", dynamic_axes={}
            )
        return
    pytest.skip("`onnx` is installed here: the exporter is exercised by the conversion tests below")


def _converter_tests_body(nlp_toys: dict[str, tuple[Toy, Path]], tmp_path: Path) -> None:
    import torch

    toy = nlp_toys["minilm-logreg"][0]
    man = manifest_v1(toy)
    backend = tb.TorchBackend()
    backend.load(write_bundle(tmp_path, toy, man), threads=1)
    data = tb.convert_minilm(backend.module)
    rng = np.random.default_rng(0)
    tokens = np.zeros((6, 3, 9), dtype=np.int64)
    for i in range(6):
        n = 3 + i
        tokens[i, 0, :n] = rng.integers(5, 40, size=n)
        tokens[i, 1, :n] = 1
    report = tb.check_conversion("minilm_embedding", data, backend.predict, tokens, threads=1)
    assert 0 < report.max_abs_diff <= tb.PARITY_ATOL["minilm_embedding"]
    mobile = vision_toy("mobilenetv3-transfer")
    mb = tb.TorchBackend()
    mb.load(write_bundle(tmp_path, mobile, manifest_v1(mobile)), threads=2)
    mdata = tb.convert_mobilenet(mb.module)
    x = torch.randn(4, 3, 224, 224).numpy().astype("float32")
    mreport = tb.check_conversion("cnn", mdata, mb.predict, x, threads=2)
    assert mreport.label_agreement == 1.0 and mreport.max_abs_diff <= tb.PARITY_ATOL["cnn"]


# `onnx` (the converter torch.onnx.export needs) is not a locked dependency (docs/dev/report/m7-v03/
# measurements.md). The conversion test is therefore DEFINED only where it is importable (run it with
# `onnx` on PYTHONPATH); in the locked environment it does not exist rather than reporting a skip as if it
# were coverage. The test above asserts the locked-environment behaviour (`ConversionUnavailable`).
if importlib.util.find_spec("onnx") is not None:

    def test_s2_the_exporter_converts_tiny_bert_and_mobilenet_when_onnx_is_present(
        nlp_toys: dict[str, tuple[Toy, Path]], tmp_path: Path
    ) -> None:
        _converter_tests_body(nlp_toys, tmp_path)


# --------------------------------------------------------------------------------------------------
# S2: the ONNX Predictors (vision small CNN, NLP token model)

PREDICTOR_CHILD = r"""
import json, sys
from pathlib import Path
import numpy as np
bundle, case = Path(sys.argv[1]), sys.argv[2]
from mlops_factory.contracts.manifests import CandidateManifestV2
from mlops_factory.interfaces.predictor import resolve_loader
man = CandidateManifestV2.model_validate_json((bundle / "candidate.json").read_text())
records = json.loads(sys.argv[3])
pred = resolve_loader(case)(bundle, man)
pred.warmup()
out = pred.predict(records)
import hashlib
digest = "sha256:" + hashlib.sha256(json.dumps(out, sort_keys=True).encode()).hexdigest()
watch = ("torch", "timm", "transformers", "safetensors", "sentence_transformers", "sklearn_onnx")
print(json.dumps({"digest": digest, "n": len(out), "heavy": sorted(m for m in watch if m in sys.modules)}))
"""


@needs_arm64
def test_s2_vision_onnx_predictor_agrees_with_legacy_within_tolerance_and_never_imports_torch(
    cnn_toy: Toy, tmp_path: Path
) -> None:
    toy, _data = onnx_vision_toy(cnn_toy)
    man = manifest_v2(toy, onnx_record())
    bundle = write_bundle(tmp_path, toy, man)
    pred = load_pred("vision_demo", bundle, man)
    assert type(backend_of(pred)._inner).__name__ == "OnnxBackend"
    out = pred.predict(toy.records)
    assert [o["label"] for o in out] == [e["label"] for e in cnn_toy.expected]
    diff = max(
        abs(o[f"score_{k}"] - e[f"score_{k}"])
        for o, e in zip(out, cnn_toy.expected, strict=True)
        for k in range(N_CLASSES)
    )
    assert 0.0 < diff < 1e-5  # probabilities of float32 graphs: not identical, far inside the contract bound
    for o in out:  # the Predictor's own distribution check still holds
        assert abs(sum(o[f"score_{k}"] for k in range(N_CLASSES)) - 1.0) < 1e-6
    assert [pred.predict([r])[0] for r in toy.records] == out  # online == batch, bit for bit
    assert pred.predict(toy.records[3:9]) == out[3:9]
    assert backend_of(pred).info.threads == 2 and backend_of(pred).info.kind == "onnxruntime"
    # the whole Predictor path in a fresh process: torch is never imported, and the digest is the same
    child = run_python(PREDICTOR_CHILD, str(bundle), "vision_demo", json.dumps(toy.records))
    assert child["heavy"] == [] and child["n"] == len(toy.records)
    assert child["digest"] == digest_of(out)


def token_model_bytes(w: np.ndarray) -> bytes:
    """tokens int64 (n, 3, t) -> Cast float -> +1 -> ReduceSum over t -> (n, 3) -> MatMul w (3, dim).

    The +1 makes every padded position count: a backend that passed the padding on would change the result."""
    n_, dim = w.shape

    def int_tensor(name: str, values: Sequence[int]) -> bytes:
        raw = np.asarray(values, dtype="<i8").tobytes()
        return bytes(
            b"".join(tb._vi(1, d) for d in (len(values),)) + tb._vi(2, 7) + tb._s(8, name) + tb._ld(9, raw)
        )

    def info(name: str, dims: Sequence[int | str], elem: int) -> bytes:
        shape = b"".join(tb._ld(1, tb._vi(1, d) if isinstance(d, int) else tb._s(2, d)) for d in dims)
        return bytes(tb._s(1, name) + tb._ld(2, tb._ld(1, tb._vi(1, elem) + tb._ld(2, shape))))

    assert n_ == 3
    nodes = [
        tb._node("Cast", ["tokens"], "f", "cast", [tb._attr_int("to", 1)]),
        tb._node("Add", ["f", "one"], "g1", "plus_one"),
        tb._node("ReduceSum", ["g1", "axes"], "s", "sum", [tb._attr_int("keepdims", 0)]),
        tb._node("MatMul", ["s", "w"], "embedding", "proj"),
    ]
    g = (
        b"".join(tb._ld(1, n) for n in nodes)
        + tb._s(2, "tokens_to_embedding")
        + tb._ld(5, tb._tensor("w", w))
        + tb._ld(5, tb._tensor("one", np.ones(1, dtype="float32")))
        + tb._ld(5, int_tensor("axes", [2]))
        + tb._ld(11, info("tokens", ["n", 3, "t"], 7))
        + tb._ld(12, info("embedding", ["n", dim], 1))
    )
    return bytes(tb._vi(1, 8) + tb._s(2, "test") + tb._ld(7, g) + tb._ld(8, tb._vi(2, tb.OPSET)))


@needs_arm64
def test_s2_nlp_onnx_predictor_runs_the_token_model_and_never_imports_torch(
    nlp_toys: dict[str, tuple[Toy, Path]], tmp_path: Path
) -> None:
    from tokenizers import Tokenizer

    base, enc_dir = nlp_toys["minilm-logreg"]
    w = np.random.default_rng(4).normal(scale=1e-3, size=(3, 16)).astype("float32")
    onnx = token_model_bytes(w)
    head = nlp_minilm.fit(
        np.random.default_rng(5).normal(size=(24, 16)), np.asarray([0, 1] * 12), seed=0, params={"C": 1.0}
    )
    head_bytes = nlp_minilm.to_bytes(head)
    toy = Toy(
        **{
            **base.__dict__,
            "files": {**base.files, "model/model.onnx": onnx, "model/model.skops": head_bytes},
            "inference_config": {
                **base.inference_config,
                nlp_p.ONNX_SOURCE_KEY: base.inference_config["encoder_weights_digest"],
            },
        }
    )
    man = manifest_v2(toy, onnx_record())
    bundle = write_bundle(tmp_path, toy, man)
    pred = load_pred("nlp_demo", bundle, man)
    out = pred.predict(toy.records)

    # the reference: the real tokenizer, the model's arithmetic in NumPy, the real head and threshold
    tok = Tokenizer.from_file(str(enc_dir / "tokenizer.json"))
    tok.no_padding()
    tok.enable_truncation(max_length=64)
    emb = []
    for r in toy.records:
        e = tok.encode(r["text"])
        n_tok = len(e.ids)  # the +1 of the graph counts once per real token
        s = np.asarray(
            [sum(e.ids) + n_tok, sum(e.attention_mask) + n_tok, sum(e.type_ids) + n_tok], dtype=np.float64
        )
        emb.append(s @ w.astype(np.float64))
    scores = nlp_minilm.score(nlp_minilm.loads(head_bytes, dim=16), np.asarray(emb))
    np.testing.assert_allclose([o["spam_score"] for o in out], scores, atol=1e-5)
    assert [o["label"] for o in out] == ["spam" if s >= 0.5 else "ham" for s in scores]
    assert [pred.predict([r])[0] for r in toy.records] == out
    assert pred.truncated(toy.records)[3] is True
    child = run_python(PREDICTOR_CHILD, str(bundle), "nlp_demo", json.dumps(toy.records))
    assert child["heavy"] == [] and child["digest"] == digest_of(out)


# --------------------------------------------------------------------------------------------------
# S3 end to end


def custom_op_model() -> bytes:
    node = tb._node("Frobnicate", ["x"], "y", "n", [])
    node = node + tb._s(7, "com.example")
    g = (
        tb._ld(1, node)
        + tb._s(2, "g")
        + tb._ld(11, _info_f("x", ["n", 1, 28, 28]))
        + tb._ld(12, _info_f("y", ["n", 10]))
    )
    return bytes(
        tb._vi(1, 8)
        + tb._ld(7, g)
        + tb._ld(8, tb._vi(2, 17))
        + tb._ld(8, tb._s(1, "com.example") + tb._vi(2, 1))
    )


def _info_f(name: str, dims: Sequence[int | str]) -> bytes:
    return bytes(tb._value_info(name, dims))


def external_data_model() -> bytes:
    w = tb._tensor("w", np.zeros((10, 784), dtype="float32"))
    w = b"".join(tb._vi(1, d) for d in (10, 784)) + tb._vi(2, 1) + tb._s(8, "w")
    w += tb._ld(13, tb._s(1, "location") + tb._s(2, "weights.bin")) + tb._vi(14, 1)
    nodes = [
        tb._node("Flatten", ["x"], "f", "flat", [tb._attr_int("axis", 1)]),
        tb._node("Gemm", ["f", "w"], "y", "g", [tb._attr_int("transB", 1)]),
    ]
    g = (
        b"".join(tb._ld(1, n) for n in nodes)
        + tb._s(2, "g")
        + tb._ld(5, w)
        + tb._ld(11, _info_f("x", ["n", 1, 28, 28]))
        + tb._ld(12, _info_f("y", ["n", 10]))
    )
    return bytes(tb._vi(1, 8) + tb._ld(7, g) + tb._ld(8, tb._vi(2, 17)))


@needs_arm64
@pytest.mark.parametrize(
    ("name", "data", "reason"),
    [
        ("custom_op", custom_op_model(), "custom_op"),
        ("external_data", external_data_model(), "external_data"),
        ("pickle", __import__("pickle").dumps({"w": [1.0]}, protocol=4), "pickle"),
    ],
)
def test_s3_a_refused_onnx_file_makes_the_vision_candidate_fail_to_load(
    name: str, data: bytes, reason: str, cnn_toy: Toy, tmp_path: Path
) -> None:
    toy, _ = onnx_vision_toy(
        cnn_toy, net_bytes=data
    )  # recorded with its true digest: only the content is wrong
    man = manifest_v2(toy, onnx_record())
    with pytest.raises(PredictorLoadError) as err:
        load_pred("vision_demo", write_bundle(tmp_path, toy, man), man)
    assert isinstance(err.value, ob.OnnxRefused) and err.value.reason == reason


@needs_arm64
def test_s3_other_refusals_of_the_vision_and_nlp_loaders(
    cnn_toy: Toy, mobilenet_toy: Toy, nlp_toys: dict[str, tuple[Toy, Path]], tmp_path: Path
) -> None:
    onnx_toy, _ = onnx_vision_toy(cnn_toy)

    def refused(toy: Toy, backend: dict[str, str], match: str) -> None:
        man = manifest_v2(toy, backend)
        with pytest.raises(PredictorLoadError, match=match):
            load_pred(toy.case, write_bundle(tmp_path, toy, man), man)

    # ONNX of a model whose preprocessing needs torch
    mobile_onnx = Toy(
        **{**mobilenet_toy.__dict__, "files": {**mobilenet_toy.files, "model/model.onnx": b"x"}}
    )
    refused(mobile_onnx, onnx_record(), "preprocessing needs torch")
    # the ONNX file is not the one made from the bundled weights
    wrong_source = Toy(
        **{
            **onnx_toy.__dict__,
            "inference_config": {**onnx_toy.inference_config, vision_p.ONNX_SOURCE_KEY: D},
        }
    )
    refused(wrong_source, onnx_record(), "bundled weights")
    no_source_cfg = {k: v for k, v in onnx_toy.inference_config.items() if k != vision_p.ONNX_SOURCE_KEY}
    refused(Toy(**{**onnx_toy.__dict__, "inference_config": no_source_cfg}), onnx_record(), "bundled weights")
    # a candidate that lists no model.onnx
    refused(cnn_toy, onnx_record(), "no artifact model/model.onnx")
    # a backend a case does not serve
    refused(
        cnn_toy,
        {"kind": "sklearn", "library": "scikit-learn", "version": "1", "format": "skops"},
        "does not serve",
    )
    refused(
        cnn_toy,
        {"kind": "xgboost", "library": "xgboost", "version": "1", "format": "ubjson"},
        "does not serve",
    )
    # TF-IDF + LogReg: nothing was measured for it, only the legacy path
    tfidf_toy = nlp_toys["tfidf-logreg"][0]
    refused(tfidf_toy, torch_record(), "not allowed")
    refused(tfidf_toy, onnx_record(), "not allowed")
    # ONNX needs the weights digest of the encoder (nlp), and a model file
    minilm_toy = nlp_toys["minilm-logreg"][0]
    refused(minilm_toy, onnx_record(), "no artifact model/model.onnx")
    bad_src = Toy(
        **{
            **minilm_toy.__dict__,
            "files": {**minilm_toy.files, "model/model.onnx": b"x"},
            "inference_config": {**minilm_toy.inference_config, nlp_p.ONNX_SOURCE_KEY: D},
        }
    )
    refused(bad_src, onnx_record(), "encoder weights digest")
    # the linear model has no deep-learning backend
    linear_like = Toy(**{**cnn_toy.__dict__, "model_id": "linear-pixels"})
    refused(linear_like, torch_record(), "legacy path only")


@needs_arm64
def test_s3_there_is_no_silent_fallback_to_another_backend_or_the_legacy_path(
    cnn_toy: Toy, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    onnx_toy, _ = onnx_vision_toy(cnn_toy)
    man = manifest_v2(onnx_toy, onnx_record())
    bundle = write_bundle(tmp_path, onnx_toy, man)
    # on an x86_64 host the onnxruntime kind is unavailable: the load fails; it does not serve with torch
    started: list[str] = []
    with monkeypatch.context() as m:
        m.setattr(registry.platform, "machine", lambda: "x86_64")
        m.setattr(tb.TorchBackend, "load", lambda *a, **k: started.append("torch"))
        with pytest.raises(BackendUnavailable, match="arm64-only"):
            load_pred("vision_demo", bundle, man)
    assert started == []
    # a candidate whose record is `torch` is never served by ONNX Runtime even though an ONNX file exists
    man_t = manifest_v2(onnx_toy, torch_record())
    pred = load_pred("vision_demo", write_bundle(tmp_path, onnx_toy, man_t), man_t)
    assert type(backend_of(pred)._inner).__name__ == "TorchBackend"


# --------------------------------------------------------------------------------------------------
# the evidence in the repo

EVIDENCE = ROOT / "docs" / "dev" / "report" / "m7-v03"


def test_the_real_candidate_evidence_is_in_the_repo_and_consistent() -> None:
    """before/after digests of the 4 real M5 candidates (`baseline.py`, read-only): 4 of 4 match,
    and they are the digests this file pins in REAL_BEFORE."""
    before = json.loads((EVIDENCE / "before.json").read_text())
    after = json.loads((EVIDENCE / "after.json").read_text())
    readme = (EVIDENCE / "README.md").read_text()
    for name in ("baseline.py", "m_prep.py", "m_bench.py", "measurements.md", "bench.jsonl", "prep.json"):
        assert (EVIDENCE / name).is_file(), name
    assert set(before) == set(after) == set(REAL_BEFORE)
    assert len([k for k in before if before[k] == after[k]]) == len(before) == 4  # the README says this
    assert "4/4" in readme and "不一致 0" in readme and "2026-11-21" in readme and "onnx" in readme
    assert {k: d["batch_digest"] for k, d in after.items()} == REAL_BEFORE
    for doc in after.values():
        assert doc["load_status"] == "loaded" and doc["online_equals_batch"] is True and doc["n"] > 0
        assert doc["batch_digest"] == doc["single_digest"]
        assert set(doc) == {
            "candidate",
            "load_status",
            "n",
            "batch_digest",
            "single_digest",
            "online_equals_batch",
        }
    # digests and numbers only: no input records, no predictions, no absolute home paths
    for name in ("before.json", "after.json", "bench.jsonl", "prep.json", "measurements.md", "README.md"):
        text = (EVIDENCE / name).read_text()
        assert "spam_score" not in text and "score_0" not in text and "/Users/" not in text, name
