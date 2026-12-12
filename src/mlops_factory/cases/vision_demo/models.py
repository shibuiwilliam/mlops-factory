"""One scoring interface over the three vision models (`predict_dev`, the dev metrics, the Predictor).

`load_scorer(model_id, files, spec, model_doc)` builds a scorer from the saved files of one model
(the work directory at training time, the verified bundle at inference time). Every scorer maps
raw (n, 28, 28) uint8 images to (n, 10) float64 class probabilities through the same per-image
path (`runtime`), so the dev prediction file and the Predictor give identical values.

`config/model.json` (`model_doc`) binds the files: model id, family, the architecture parameters
needed to rebuild the network, the digest of the preprocessing spec the model was trained with,
the thread count and the chunk size, and (transfer) the digest of the backbone the head was
trained on. A spec whose digest differs is refused (a normalisation mismatch); so is a safetensors
file whose own metadata names another spec, and a bundled backbone whose digest is not the one in
`model.json` and in the head's metadata.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from mlops_factory.canonical import digest_bytes
from mlops_factory.cases.vision_demo import LABEL_RULE, N_CLASSES, cnn, linear, transfer
from mlops_factory.cases.vision_demo.artifacts import ArtifactError
from mlops_factory.cases.vision_demo.preprocess import (
    MOBILENET_VERSION,
    PIXELS_VERSION,
    check_spec,
    mobilenet_tensor,
    pixels_matrix,
    pixels_tensor,
    spec_digest,
)
from mlops_factory.cases.vision_demo.runtime import CHUNK, chunked_logits, softmax_rows

MODEL_DOC_SCHEMA = "factory.vision.model/v1"
# experiment-contract model id -> {file name: loader}; loaders match the case's experiment.yaml
MODEL_FILES: dict[str, dict[str, str]] = {
    "linear-pixels": {"model.skops": "skops"},
    "small-cnn": {"model.safetensors": "safetensors"},
    "mobilenetv3-transfer": {"backbone.safetensors": "safetensors", "head.safetensors": "safetensors"},
}
FAMILIES: dict[str, str] = {
    "linear-pixels": linear.FAMILY,
    "small-cnn": cnn.FAMILY,
    "mobilenetv3-transfer": transfer.FAMILY,
}
SPEC_VERSIONS: dict[str, str] = {
    "linear-pixels": PIXELS_VERSION,
    "small-cnn": PIXELS_VERSION,
    "mobilenetv3-transfer": MOBILENET_VERSION,
}


class Scorer(Protocol):
    def probabilities(self, images: np.ndarray) -> np.ndarray: ...


def labels_of(probabilities: np.ndarray) -> np.ndarray:
    """`label` = the class with the largest probability (the lowest index on a tie)."""
    out: np.ndarray = np.argmax(np.asarray(probabilities), axis=1).astype(np.int64)
    return out


@dataclass(frozen=True)
class LinearScorer:
    model: Any
    spec: Mapping[str, Any]

    def probabilities(self, images: np.ndarray) -> np.ndarray:
        return softmax_rows(linear.logits(self.model, pixels_matrix(images, self.spec)))


@dataclass(frozen=True)
class TorchScorer:
    net: Any
    to_tensor: Any
    spec: Mapping[str, Any]
    threads: int

    def probabilities(self, images: np.ndarray) -> np.ndarray:
        logits = chunked_logits(self.net, lambda x: self.to_tensor(x, self.spec), images, self.threads)
        return softmax_rows(logits)


def model_doc(
    model_id: str, spec: Mapping[str, Any], *, threads: int, architecture: Mapping[str, Any]
) -> dict[str, Any]:
    return {
        "schema_version": MODEL_DOC_SCHEMA,
        "model_id": model_id,
        "family": FAMILIES[model_id],
        "n_classes": N_CLASSES,
        "label_rule": LABEL_RULE,
        "preprocess_version": str(spec["version"]),
        "preprocess_digest": spec_digest(spec),
        "torch_threads": int(threads),
        "chunk_size": CHUNK,
        "architecture": dict(architecture),
    }


def check_model_doc(model_id: str, doc: object, spec: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(doc, dict) or doc.get("schema_version") != MODEL_DOC_SCHEMA:
        raise ArtifactError("model.json is not a vision model document")
    if doc.get("model_id") != model_id or doc.get("family") != FAMILIES[model_id]:
        raise ArtifactError("model.json describes another model")
    if doc.get("n_classes") != N_CLASSES or doc.get("label_rule") != LABEL_RULE:
        raise ArtifactError("model.json class rule is not supported")
    if doc.get("preprocess_version") != SPEC_VERSIONS[model_id]:
        raise ArtifactError("model.json names a preprocessing of another model family")
    if doc.get("preprocess_digest") != spec_digest(spec):
        raise ArtifactError("the preprocessing differs from the one the model was trained with")
    if doc.get("chunk_size") != CHUNK:
        raise ArtifactError("model.json chunk size differs from this adapter's")
    threads = doc.get("torch_threads")
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        raise ArtifactError("model.json torch_threads must be a positive integer")
    if not isinstance(doc.get("architecture"), dict):
        raise ArtifactError("model.json has no architecture")
    return doc


def _meta_matches(meta: Mapping[str, Any], doc: Mapping[str, Any], part: str) -> None:
    if meta.get("preprocess_digest") != doc["preprocess_digest"] or meta.get("part") != part:
        raise ArtifactError(f"{part} weights were trained with another preprocessing")


def load_scorer(
    model_id: str,
    files: Mapping[str, Path],
    spec: object,
    doc: object,
    trusted: tuple[str, ...] = linear.TRUSTED_TYPES,
) -> Scorer:
    """`files`: {file name of MODEL_FILES[model_id]: path}. Raises ArtifactError or PreprocessError."""
    if model_id not in MODEL_FILES:
        raise ValueError(f"unknown vision model {model_id!r}")
    checked = check_spec(spec)
    if checked["version"] != SPEC_VERSIONS[model_id]:
        raise ArtifactError("the bundled preprocessing belongs to another model family")
    d = check_model_doc(model_id, doc, checked)
    threads = int(d["torch_threads"])
    if model_id == "linear-pixels":
        return LinearScorer(linear.loads(files["model.skops"].read_bytes(), trusted), checked)
    if model_id == "small-cnn":
        channels = d["architecture"].get("channels")
        if not isinstance(channels, list) or len(channels) != 2:
            raise ArtifactError("model.json has no CNN channels")
        net, meta = cnn.load(files["model.safetensors"].read_bytes(), channels)
        _meta_matches(meta, d, "cnn")
        return TorchScorer(net, pixels_tensor, checked, threads)
    num_features = d["architecture"].get("num_features")
    if isinstance(num_features, bool) or not isinstance(num_features, int):
        raise ArtifactError("model.json has no backbone feature size")
    weights = files["backbone.safetensors"].read_bytes()
    head, meta = transfer.load_head(files["head.safetensors"].read_bytes(), num_features)
    _meta_matches(meta, d, "head")
    # the head was trained on one backbone: the bundled weights must be exactly those
    got = digest_bytes(weights)
    if got != d["architecture"].get("backbone_weights_digest") or got != meta.get("backbone_weights_digest"):
        raise ArtifactError("the bundled backbone is not the one the head was trained on")
    backbone, _info = transfer.build_backbone(weights, num_features)
    return TorchScorer(transfer.TransferNet(backbone, head), mobilenet_tensor, checked, threads)
