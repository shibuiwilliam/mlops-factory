"""Predictor for frozen vision candidates (U05; `interfaces/predictor.py`, `interfaces/cases.py`).

Input: one record per image, exactly `{"image_png": <standard base64 PNG>}` (rule V1). `validate`
rejects with `InvalidInput` (record index and field, never the value): a non-list input, more than
`MAX_BATCH` records, a record that is not an object, a missing / null / extra field, and every
`png.PngError` (non-string, too long, non-canonical base64, not a PNG, not 28x28 8-bit grayscale,
any chunk other than IHDR/IDAT/IEND (APNG frames, text, ICC profiles...), truncated, oversized or
decompression-bomb data). The pixels are reconstructed by `png` itself from the checked stream;
no general image decoder runs. Its normalised record is `{"image": (28, 28)
uint8}`: the raw pixels (V2); normalisation happens in the bundled preprocessing only.

Output per record, in the declared order: `label` (int, the most probable class) and `score_0` ..
`score_9` (float class probabilities, sum 1 within 1e-6). The values are the ones the dev
prediction file holds for the same pixels (same per-image path, `runtime`).

Backends (V03, ADR-0070): a candidate whose manifest records an `inference_backend` (candidate.v2) is served
through it: `torch` (small-cnn, mobilenetv3-transfer; safetensors) or `onnxruntime` (small-cnn only: the
MobileNet preprocessing is torch work, and the ONNX path must not import torch). The Predictor keeps the
validation, the preprocessing spec checks, the softmax and the output schema; the backend only maps the
normalised float32 tensor to logits. A candidate with NO record (every M5 `candidate.v1`) takes the legacy
path below unchanged, byte for byte.

`load` refuses (PredictorLoadError) a bundle whose schemas are not `interfaces/cases.py`'s, whose
artifacts do not match their digests or loaders, whose preprocessing differs from the one recorded
in `inference_config`, the candidate's transforms and `config/model.json`, or (transfer) whose
bundled backbone is not the one recorded in `inference_config.backbone_weights_digest`, the
`backbone.<arch>` transform, `config/model.json` and the head's safetensors metadata.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from mlops_factory.backends import onnx_backend as _onnx_backend  # noqa: F401  (installs the factory)
from mlops_factory.backends import torch_backend as _torch_backend  # noqa: F401  (installs the factory)
from mlops_factory.backends.matrix_backend import check_legacy_record, open_backend
from mlops_factory.backends.registry import InferenceBackend, RecordedBackend
from mlops_factory.canonical import CanonicalError, digest_bytes, digest_file, digest_json
from mlops_factory.cases.vision_demo import BACKBONE_ARCH, CASE, LABEL_RULE, N_CLASSES, linear
from mlops_factory.cases.vision_demo.artifacts import ArtifactError, read_json
from mlops_factory.cases.vision_demo.builder import FIELD, blank_record
from mlops_factory.cases.vision_demo.models import (
    MODEL_FILES,
    SPEC_VERSIONS,
    Scorer,
    check_model_doc,
    labels_of,
    load_scorer,
)
from mlops_factory.cases.vision_demo.png import PngError, image_from_base64
from mlops_factory.cases.vision_demo.preprocess import (
    PreprocessError,
    check_spec,
    mobilenet_tensor,
    spec_digest,
)
from mlops_factory.cases.vision_demo.runtime import CHUNK, softmax_rows
from mlops_factory.contracts.manifests import CandidateManifest
from mlops_factory.interfaces.cases import MAX_BATCH, input_schema, output_schema
from mlops_factory.interfaces.predictor import InvalidInput, PredictorInfo, PredictorLoadError

INPUT_SCHEMA: dict[str, Any] = input_schema(CASE)
OUTPUT_SCHEMA: dict[str, Any] = output_schema(CASE)
OUTPUT_FIELDS = ("label", *(f"score_{k}" for k in range(N_CLASSES)))
PREPROCESS_ARTIFACT = "transform/preprocess.json"
MODEL_DOC_ARTIFACT = "config/model.json"
BACKBONE_ARTIFACT = "model/backbone.safetensors"
SUM_TOLERANCE = 1e-6


class VisionPredictor:
    def __init__(self, info: PredictorInfo, scorer: Scorer) -> None:
        self._info = info
        self._scorer = scorer

    @property
    def info(self) -> PredictorInfo:
        return self._info

    def validate(self, records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        if isinstance(records, Mapping | str | bytes) or not isinstance(records, Sequence):
            raise InvalidInput([{"index": -1, "field": "*", "error": "records must be a list of objects"}])
        if len(records) > self._info.max_batch:
            raise InvalidInput(
                [{"index": -1, "field": "*", "error": f"more than {self._info.max_batch} records"}]
            )
        errors: list[dict[str, Any]] = []
        out: list[dict[str, Any]] = []
        for i, rec in enumerate(records):
            if not isinstance(rec, Mapping):
                errors.append({"index": i, "field": "*", "error": "record must be an object"})
                continue
            names = [k if isinstance(k, str) else repr(k) for k in rec]
            extra = sorted(set(names) - {FIELD})
            if extra:
                errors.append({"index": i, "field": ",".join(extra)[:200], "error": "unexpected field"})
            if FIELD not in rec:
                errors.append({"index": i, "field": FIELD, "error": "missing field"})
                continue
            if rec[FIELD] is None:
                errors.append({"index": i, "field": FIELD, "error": "missing value"})
                continue
            try:
                out.append({"image": image_from_base64(rec[FIELD])})
            except PngError as exc:
                errors.append({"index": i, "field": FIELD, "error": str(exc)})
        if errors:
            raise InvalidInput(errors)
        return out

    def predict(self, records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        rows = self.validate(records)
        if not rows:
            return []
        probs = self._scorer.probabilities(np.stack([r["image"] for r in rows]))
        if not np.isfinite(probs).all() or np.abs(probs.sum(axis=1) - 1.0).max() > SUM_TOLERANCE:
            raise RuntimeError("model produced probabilities that are not a distribution")
        labels = labels_of(probs)
        return [
            {"label": int(labels[i]), **{f"score_{k}": float(probs[i, k]) for k in range(N_CLASSES)}}
            for i in range(len(rows))
        ]

    def warmup(self) -> None:
        self.predict([blank_record()])


def _artifact(bundle_dir: Path, manifest: CandidateManifest, name: str, loader: str) -> Path:
    entry = next((a for a in manifest.artifacts if a.path == name), None)
    if entry is None:
        raise PredictorLoadError(f"candidate has no artifact {name}")
    if entry.loader != loader:
        raise PredictorLoadError(f"{name} is declared with loader {entry.loader}, expected {loader}")
    p = bundle_dir / "artifacts" / name
    if not p.is_file():
        raise PredictorLoadError(f"bundle is missing {name}")
    if digest_file(p) != entry.digest:
        raise PredictorLoadError(f"{name} does not match its digest in the candidate")
    return p


def _check_config(manifest: CandidateManifest, spec: dict[str, Any], doc: dict[str, Any]) -> None:
    cfg = manifest.inference_config
    if cfg.get("n_classes") != N_CLASSES or cfg.get("label_rule") != LABEL_RULE:
        raise PredictorLoadError("inference_config class rule is not supported")
    if cfg.get("preprocess_digest") != spec_digest(spec) or cfg.get("preprocess_version") != spec.get(
        "version"
    ):
        raise PredictorLoadError("inference_config names another preprocessing than the bundled one")
    if cfg.get("torch_threads") != doc.get("torch_threads") or cfg.get("chunk_size") != CHUNK:
        raise PredictorLoadError("inference_config threads / chunk size disagree with config/model.json")
    refs = {t.name: t for t in manifest.transforms}
    pre = refs.get(str(spec.get("version", "")).split("/")[0])
    if pre is None or pre.version != spec.get("version") or pre.params_digest != spec_digest(spec):
        raise PredictorLoadError("the candidate's preprocessing transform is not the bundled one")
    if manifest.model_id != "mobilenetv3-transfer":
        return
    # the backbone the lineage names (inference_config, transforms, config/model.json) must be the
    # bundled file; the head's own metadata is compared in models.load_scorer
    entry = next((a for a in manifest.artifacts if a.path == BACKBONE_ARTIFACT), None)
    bb = refs.get(f"backbone.{BACKBONE_ARCH}")
    raw_arch = doc.get("architecture")
    arch: dict[str, Any] = raw_arch if isinstance(raw_arch, dict) else {}
    if (
        entry is None
        or bb is None
        or cfg.get("backbone_weights_digest") != entry.digest
        or bb.params_digest != entry.digest
        or arch.get("backbone_weights_digest") != entry.digest
        or bb.version != cfg.get("backbone_revision")
        or cfg.get("backbone_architecture") != BACKBONE_ARCH
    ):
        raise PredictorLoadError("the bundled backbone is not the one its lineage records")


BACKEND_KINDS = frozenset({"torch", "onnxruntime"})  # the kinds a candidate.v2 may record (besides legacy)
ONNX_MODEL = "model/model.onnx"
ONNX_SOURCE_KEY = (
    "onnx_source_digest"  # inference_config: digest of the safetensors the ONNX file was made from
)


def pixels_input(images: np.ndarray, spec: Mapping[str, Any]) -> np.ndarray:
    """(n, 1, 28, 28) float32 input of the small CNN, in NumPy (the ONNX path must not import torch).

    Equal to `preprocess.pixels_tensor` bit for bit: float32 division by 255, subtraction of the float32
    mean, true division by the float32 std. (A test checks every pixel value against `pixels_tensor`.)"""
    x = np.asarray(images, dtype=np.uint8).astype(np.float32) / np.float32(255.0)
    out: np.ndarray = (x - np.float32(spec["mean"][0])) / np.float32(spec["std"][0])
    return out[:, None, :, :]


class BackendScorer:
    """The vision `Scorer` over an `InferenceBackend` (candidate.v2): the Predictor prepares the model input
    and takes the softmax; the backend maps the input to logits."""

    def __init__(self, backend: InferenceBackend, spec: Mapping[str, Any], model_id: str) -> None:
        self._backend = backend
        self._spec = spec
        self._model_id = model_id

    def probabilities(self, images: np.ndarray) -> np.ndarray:
        if self._model_id == "mobilenetv3-transfer":
            x = mobilenet_tensor(images, self._spec).numpy()  # torch work: only the torch backend gets here
        else:
            x = pixels_input(images, self._spec)
        logits = self._backend.predict(x)
        if logits.shape != (x.shape[0], N_CLASSES):
            raise RuntimeError("the backend returned logits of an unexpected shape")
        return softmax_rows(logits)


def _check_head_meta(path: Path, doc: Mapping[str, Any], part: str) -> None:
    """The safetensors metadata of a model file must name the preprocessing the model was trained with
    (the legacy `models._meta_matches` rule)."""
    from mlops_factory.cases.vision_demo.artifacts import read_safetensors

    _tensors, meta = read_safetensors(path.read_bytes())
    if meta.get("preprocess_digest") != doc["preprocess_digest"] or meta.get("part") != part:
        raise PredictorLoadError(f"{part} weights were trained with another preprocessing")


def _backend_scorer(
    bundle_dir: Path,
    manifest: CandidateManifest,
    recorded: RecordedBackend,
    spec: object,
    doc: object,
) -> Scorer:
    model_id = manifest.model_id
    if model_id == "linear-pixels":
        raise PredictorLoadError("the linear-pixels model is served by the legacy path only")
    if recorded.kind == "onnxruntime" and model_id != "small-cnn":
        raise PredictorLoadError(
            "onnxruntime serves the small-cnn only: the MobileNet preprocessing needs torch, "
            "and the ONNX serving path must not import it"
        )
    checked = check_spec(spec)
    if checked["version"] != SPEC_VERSIONS[model_id]:
        raise PredictorLoadError("the bundled preprocessing belongs to another model family")
    d = check_model_doc(model_id, doc, checked)
    files = {
        name: _artifact(bundle_dir, manifest, f"model/{name}", loader)
        for name, loader in MODEL_FILES[model_id].items()
    }
    if recorded.kind == "onnxruntime":
        _artifact(bundle_dir, manifest, ONNX_MODEL, "json")  # present and digest-checked (loader: stand-in)
        entry = next(a for a in manifest.artifacts if a.path == "model/model.safetensors")
        if manifest.inference_config.get(ONNX_SOURCE_KEY) != entry.digest:
            raise PredictorLoadError(
                f"inference_config {ONNX_SOURCE_KEY} is not the digest of the bundled weights"
            )
    elif model_id == "small-cnn":
        _check_head_meta(files["model.safetensors"], d, "cnn")
    else:
        _check_head_meta(files["head.safetensors"], d, "head")
    threads = int(d["torch_threads"])
    backend = open_backend("cnn", recorded, bundle_dir, threads=threads, allowed_kinds=BACKEND_KINDS)
    scorer = BackendScorer(backend, checked, model_id)
    size = 28 if model_id == "small-cnn" else int(checked["image_size"])
    probe = np.zeros((1, size, size), dtype=np.uint8)
    if scorer.probabilities(probe).shape != (1, N_CLASSES):
        raise PredictorLoadError("the backend does not output ten class scores")
    return scorer


def load(bundle_dir: Path, manifest: CandidateManifest) -> VisionPredictor:
    """Load a verified bundle directory (R02 layout). Raises `PredictorLoadError`."""
    if manifest.case != CASE:
        raise PredictorLoadError(f"candidate is for case {manifest.case}, not {CASE}")
    if manifest.model_id not in MODEL_FILES:
        raise PredictorLoadError(f"unknown vision model {manifest.model_id!r}")
    recorded = getattr(manifest, "inference_backend", None)  # candidate.v2 only
    legacy = check_legacy_record(recorded)  # M5 candidates (no record): the legacy path, unchanged
    cand = bundle_dir / "candidate.json"
    if not cand.is_file() or digest_bytes(cand.read_bytes()) != manifest.content_digest():
        raise PredictorLoadError("bundle candidate.json does not match the candidate digest")
    for rel, want, ours in (
        ("schema/input.json", manifest.input_schema, INPUT_SCHEMA),
        ("schema/output.json", manifest.output_schema, OUTPUT_SCHEMA),
    ):
        p = bundle_dir / rel
        if not p.is_file() or digest_file(p) != want:
            raise PredictorLoadError(f"bundle {rel} does not match the candidate")
        if digest_json(ours) != want:
            raise PredictorLoadError(f"{rel} is not the schema of interfaces/cases.py")
    try:
        spec = read_json(_artifact(bundle_dir, manifest, PREPROCESS_ARTIFACT, "json"))
        doc = read_json(_artifact(bundle_dir, manifest, MODEL_DOC_ARTIFACT, "json"))
        if not isinstance(spec, dict) or not isinstance(doc, dict):
            raise PredictorLoadError("bundled preprocessing / model document must be objects")
        _check_config(manifest, spec, doc)
        if legacy:
            files = {
                name: _artifact(bundle_dir, manifest, f"model/{name}", loader)
                for name, loader in MODEL_FILES[manifest.model_id].items()
            }
            trusted = tuple(
                t
                for a in manifest.artifacts
                if a.loader == "skops"
                for t in a.trusted_types
                if t in linear.TRUSTED_TYPES
            )
            scorer = load_scorer(manifest.model_id, files, spec, doc, trusted)
        else:
            assert recorded is not None
            scorer = _backend_scorer(bundle_dir, manifest, recorded, spec, doc)
    except PredictorLoadError:
        raise
    except (ArtifactError, PreprocessError, CanonicalError, OSError, ValueError, KeyError, TypeError) as exc:
        raise PredictorLoadError(f"cannot load {manifest.model_id}: {str(exc)[:400]}") from exc
    info = PredictorInfo(
        case=CASE,
        candidate=manifest.content_digest(),
        model_id=manifest.model_id,
        model_version=manifest.run.mlflow_model_version,
        input_schema=manifest.input_schema,
        output_schema=manifest.output_schema,
        preprocess_version=str(spec["version"]),
        max_batch=MAX_BATCH,
    )
    return VisionPredictor(info, scorer)
