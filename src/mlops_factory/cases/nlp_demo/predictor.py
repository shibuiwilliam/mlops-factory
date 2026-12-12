"""Predictor for frozen NLP candidates (U06; protocol in `interfaces/predictor.py`, schemas in
`interfaces/cases.py`).

Input: records `{"text": str}` (rule N1). A text that is empty, whitespace only, longer than 2,000
characters, holds a NUL character or a lone surrogate, or is not exactly a `str` (a subclass is
refused: it could redefine `str()`) is rejected with
`InvalidInput`; so are a missing or extra field, a non-object record and more than `MAX_BATCH`
records. Error entries name the record index and the field, never the text (nor a client-chosen
field name). Every other text is scored as data: unknown characters, instructions, URLs and
phone-like strings change nothing but the score. Long but valid texts are scored in full by the
TF-IDF model and truncated by the tokenizer at the frozen token limit by the MiniLM model
(`truncated()` tells which).

Output per record: `{"spam_score": float, "threshold": float, "label": "spam" | "ham"}` with
`label == "spam"` exactly when `spam_score >= threshold` (the frozen dev threshold). Nothing is
re-fitted, nothing is written, and the text is not kept.

Backends (V03, ADR-0070): the MiniLM candidate's encoder may be served through an `inference_backend`
recorded by a candidate.v2: `torch` (the same weights and operations as the legacy `Encoder`, so the same
numbers) or `onnxruntime` (the ONNX file converted from those weights; the ONNX serving path must not import
torch, and the tokenizer is the `tokenizers` library). The Predictor keeps the validation, tokenisation,
head, threshold and output schema. `tfidf-logreg` has no backend (nothing was measured for it): it is legacy.
A candidate with NO record (every M5 `candidate.v1`) takes the legacy path unchanged, byte for byte.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np

from mlops_factory.backends import onnx_backend as _onnx_backend  # noqa: F401  (installs the factory)
from mlops_factory.backends import torch_backend as _torch_backend  # noqa: F401  (installs the factory)
from mlops_factory.backends.matrix_backend import check_legacy_record, open_backend
from mlops_factory.backends.registry import InferenceBackend, RecordedBackend, resolve_kind
from mlops_factory.canonical import CanonicalError, digest_bytes, digest_file, digest_json
from mlops_factory.cases.nlp_demo import CASE, LABEL_RULE, MODEL_DIRS, SCORE_DIRECTION, minilm
from mlops_factory.cases.nlp_demo import text as tx
from mlops_factory.cases.nlp_demo.artifacts import ArtifactError, read_json
from mlops_factory.cases.nlp_demo.encoder import (
    ENCODER_VERSION,
    TORCH_THREADS,
    WEIGHTS,
    Encoder,
    EncoderError,
    _check_configs,
)
from mlops_factory.cases.nlp_demo.models import TRUSTED, MinilmScorer, Scorer, load_scorer
from mlops_factory.contracts.manifests import CandidateManifest
from mlops_factory.interfaces.cases import MAX_BATCH, input_schema, output_schema
from mlops_factory.interfaces.predictor import InvalidInput, PredictorInfo, PredictorLoadError

MODEL_ARTIFACT = "model/model.skops"
PREPROCESS_ARTIFACT = "transform/preprocess.json"
THRESHOLD_ARTIFACT = "config/threshold.json"
ENCODER_ARTIFACT = "transform/encoder.json"
ENCODER_PREFIX = "model/encoder/"
INPUT_SCHEMA: dict[str, Any] = input_schema(CASE)
OUTPUT_SCHEMA: dict[str, Any] = output_schema(CASE)
PREPROCESS_VERSIONS: dict[str, str] = {
    "tfidf-logreg": tx.TEXT_VERSION,
    "minilm-logreg": f"{tx.TEXT_VERSION}+{ENCODER_VERSION}",
}


class NlpPredictor:
    def __init__(self, info: PredictorInfo, scorer: Scorer, threshold: float) -> None:
        if not math.isfinite(threshold):
            raise PredictorLoadError("threshold must be finite")
        self._info = info
        self._scorer = scorer
        self._threshold = float(threshold)

    @property
    def info(self) -> PredictorInfo:
        return self._info

    @property
    def threshold(self) -> float:
        return self._threshold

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
            extra = [k for k in rec if k not in tx.INPUT_FIELDS]
            if extra:  # the names are client data: counted, not echoed
                errors.append(
                    {"index": i, "field": "*", "error": f"unexpected field ({len(extra)} not in the schema)"}
                )
            if tx.TEXT not in rec:
                errors.append({"index": i, "field": tx.TEXT, "error": "missing field"})
                continue
            value = rec[tx.TEXT]
            why = "missing value" if value is None else tx.text_error(value)
            if why is not None:
                errors.append({"index": i, "field": tx.TEXT, "error": why})
                continue
            out.append({tx.TEXT: value})  # exactly the validated object (`type(value) is str`)
        if errors:
            raise InvalidInput(errors)
        return out

    def predict(self, records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        rows = self.validate(records)
        if not rows:
            return []
        scores = self._scorer.score([r[tx.TEXT] for r in rows])
        if scores.shape != (len(rows),) or not np.isfinite(scores).all():
            raise RuntimeError("model produced a non-finite or misaligned spam score")
        t = self._threshold
        return [
            {"spam_score": float(s), "threshold": t, "label": tx.POSITIVE if s >= t else tx.NEGATIVE}
            for s in scores
        ]

    def truncated(self, records: Sequence[Mapping[str, Any]]) -> list[bool]:
        """Which (valid) texts the frozen token limit truncates (always False for TF-IDF)."""
        rows = self.validate(records)
        if isinstance(self._scorer, MinilmScorer):
            return [bool(v) for v in self._scorer.truncated([r[tx.TEXT] for r in rows])]
        return [False] * len(rows)

    def warmup(self) -> None:
        self.predict([{tx.TEXT: tx.EXAMPLE_TEXT}])


def _entry(manifest: CandidateManifest, name: str) -> Any:
    entry = next((a for a in manifest.artifacts if a.path == name), None)
    if entry is None:
        raise PredictorLoadError(f"candidate has no artifact {name}")
    return entry


def _artifact(bundle_dir: Path, manifest: CandidateManifest, name: str) -> Path:
    entry = _entry(manifest, name)
    p = bundle_dir / "artifacts" / name
    if not p.is_file():
        raise PredictorLoadError(f"bundle is missing {name}")
    if digest_file(p) != entry.digest:
        raise PredictorLoadError(f"{name} does not match its digest in the candidate")
    return p


def _check_bundle(bundle_dir: Path, manifest: CandidateManifest) -> None:
    if manifest.case != CASE:
        raise PredictorLoadError(f"candidate is for case {manifest.case}, not {CASE}")
    if manifest.model_id not in MODEL_DIRS:
        raise PredictorLoadError(f"unknown nlp model {manifest.model_id!r}")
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
            raise PredictorLoadError(f"{rel} is not the schema of interfaces/cases.py for nlp")


def _encoder(
    bundle_dir: Path, manifest: CandidateManifest, cfg: Mapping[str, Any]
) -> tuple[Path, dict[str, Any]]:
    doc = read_json(_artifact(bundle_dir, manifest, ENCODER_ARTIFACT))
    if not isinstance(doc, dict) or not isinstance(doc.get("files"), dict):
        raise PredictorLoadError("transform/encoder.json is not an encoder identity")
    for rel, digest in doc["files"].items():
        entry = _entry(manifest, ENCODER_PREFIX + rel)
        if entry.digest != digest:
            raise PredictorLoadError(f"encoder file {rel} differs from encoder.json")
        _artifact(bundle_dir, manifest, ENCODER_PREFIX + rel)
    if cfg.get("encoder_weights_digest") != doc.get("weights_digest"):
        raise PredictorLoadError("inference_config encoder weights digest disagrees with encoder.json")
    if cfg.get("max_seq_length") != doc.get("max_seq_length"):
        raise PredictorLoadError("inference_config max_seq_length disagrees with encoder.json")
    return bundle_dir / "artifacts" / ENCODER_PREFIX.rstrip("/"), doc


BACKEND_KINDS = frozenset({"torch", "onnxruntime"})  # the kinds a candidate.v2 may record (besides legacy)
ONNX_MODEL = "model/model.onnx"
ONNX_SOURCE_KEY = "onnx_source_digest"  # inference_config: weights digest the ONNX file was converted from


class BackendEncoder:
    """The `Encoder` interface (`encode`, `truncated`, `token_counts`) over an `InferenceBackend`: the
    `tokenizers` tokenizer of the bundle (truncation at the frozen limit, no padding) turns each text into
    ids, mask and token types; the backend returns the normalised embeddings. Nothing here imports torch."""

    def __init__(
        self, backend: InferenceBackend, tokenizer_file: Path, max_seq_length: int, dim: int
    ) -> None:
        from tokenizers import Tokenizer

        self._backend = backend
        self.max_seq_length = int(max_seq_length)
        self.dim = int(dim)
        self._tok = Tokenizer.from_file(str(tokenizer_file))
        self._tok.no_padding()
        self._tok.enable_truncation(max_length=self.max_seq_length)
        self._count = Tokenizer.from_file(str(tokenizer_file))
        self._count.no_padding()
        self._count.no_truncation()
        self._lock = threading.Lock()
        if self.encode([tx.EXAMPLE_TEXT]).shape != (1, self.dim):
            raise PredictorLoadError("the backend's embedding width is not the encoder's dim")

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """(n, dim) float64 embeddings, one text per forward pass (inside the backend)."""
        with self._lock:
            encs = [self._tok.encode(t) for t in texts]
        if not encs:
            return np.zeros((0, self.dim), dtype=np.float64)
        width = max(len(e.ids) for e in encs)
        batch = np.zeros((len(encs), 3, width), dtype=np.int64)
        for i, e in enumerate(encs):
            n = len(e.ids)
            batch[i, 0, :n], batch[i, 1, :n], batch[i, 2, :n] = e.ids, e.attention_mask, e.type_ids
        out = np.asarray(self._backend.predict(batch), dtype=np.float64)
        if out.shape != (len(encs), self.dim) or not np.isfinite(out).all():
            raise RuntimeError("the backend returned embeddings of an unexpected shape or non-finite values")
        return out

    def token_counts(self, texts: Sequence[str]) -> np.ndarray:
        with self._lock:
            return np.asarray([len(self._count.encode(t).ids) for t in texts], dtype=np.int64)

    def truncated(self, texts: Sequence[str]) -> np.ndarray:
        return self.token_counts(texts) > self.max_seq_length


def _backend_scorer(
    bundle_dir: Path,
    manifest: CandidateManifest,
    recorded: RecordedBackend,
    enc_dir: Path,
    enc_doc: Mapping[str, Any],
    model_file: Path,
    trusted: tuple[str, ...],
) -> Scorer:
    """The MiniLM scorer whose encoder runs through the recorded backend (the head is the legacy one)."""
    if enc_doc.get("version") != ENCODER_VERSION:
        raise PredictorLoadError("encoder.json is not a supported encoder identity")
    if (enc_doc.get("pooling"), enc_doc.get("normalize"), enc_doc.get("torch_threads")) != (
        "mean",
        "l2",
        TORCH_THREADS,
    ):
        raise PredictorLoadError("encoder.json pooling / normalisation / threads are not supported")
    facts = _check_configs(enc_dir, int(enc_doc["max_seq_length"]))
    dim = int(facts["dim"])
    if int(enc_doc.get("dim", -1)) != dim:
        raise PredictorLoadError("encoder.json dim disagrees with config.json")
    if recorded.kind == "onnxruntime":
        _artifact(bundle_dir, manifest, ONNX_MODEL)  # present and digest-checked
        if manifest.inference_config.get(ONNX_SOURCE_KEY) != enc_doc.get("weights_digest"):
            raise PredictorLoadError(f"inference_config {ONNX_SOURCE_KEY} is not the encoder weights digest")
    elif enc_doc["files"].get(WEIGHTS) is None:
        raise PredictorLoadError("the encoder weights are not listed in encoder.json")
    backend = open_backend(
        "minilm_embedding", recorded, bundle_dir, threads=TORCH_THREADS, allowed_kinds=BACKEND_KINDS
    )
    encoder = BackendEncoder(backend, enc_dir / "tokenizer.json", int(enc_doc["max_seq_length"]), dim)
    head = minilm.load(model_file, dim=dim, trusted=trusted)
    return MinilmScorer(head, cast(Encoder, encoder))


def load(bundle_dir: Path, manifest: CandidateManifest) -> NlpPredictor:
    """Load a verified bundle directory (R02 layout). Raises `PredictorLoadError`."""
    _check_bundle(bundle_dir, manifest)
    model_id = manifest.model_id
    recorded = getattr(manifest, "inference_backend", None)  # candidate.v2 only
    legacy = check_legacy_record(recorded)  # M5 candidates (no record): the legacy path, unchanged
    try:
        spec = read_json(_artifact(bundle_dir, manifest, PREPROCESS_ARTIFACT))
        if spec != tx.spec(model_id):
            raise PredictorLoadError(f"bundle preprocessing is not {tx.TEXT_VERSION} for {model_id}")
        frozen = read_json(_artifact(bundle_dir, manifest, THRESHOLD_ARTIFACT))
        cfg = manifest.inference_config
        threshold = cfg.get("threshold")
        if isinstance(threshold, bool) or not isinstance(threshold, int | float):
            raise PredictorLoadError("inference_config has no numeric threshold")
        if cfg.get("score_direction") != SCORE_DIRECTION or cfg.get("label_rule") != LABEL_RULE:
            raise PredictorLoadError("inference_config score direction / label rule is not supported")
        if not isinstance(frozen, dict) or frozen.get("threshold") != threshold:
            raise PredictorLoadError("config/threshold.json disagrees with the frozen threshold")
        entry = _entry(manifest, MODEL_ARTIFACT)
        if entry.loader != "skops":
            raise PredictorLoadError(f"candidate has no skops artifact {MODEL_ARTIFACT}")
        allowed = TRUSTED[model_id]
        trusted = tuple(t for t in entry.trusted_types if t in allowed)
        model_file = _artifact(bundle_dir, manifest, MODEL_ARTIFACT)
        if model_id == "minilm-logreg":
            enc_dir, enc_doc = _encoder(bundle_dir, manifest, cfg)
            if legacy:
                scorer: Scorer = load_scorer(
                    model_id, model_file, encoder_dir=enc_dir, encoder_doc=enc_doc, trusted=trusted
                )
            else:
                assert recorded is not None
                scorer = _backend_scorer(
                    bundle_dir, manifest, recorded, enc_dir, enc_doc, model_file, trusted
                )
        else:
            if not legacy:
                assert recorded is not None
                resolve_kind("tfidf_linear", recorded)  # raises: only `legacy` is allowed for TF-IDF
                raise PredictorLoadError("tfidf-logreg is served by the legacy path only")
            scorer = load_scorer(model_id, model_file, trusted=trusted)
    except PredictorLoadError:
        raise
    except (
        ArtifactError,
        EncoderError,
        CanonicalError,
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
    ) as exc:
        raise PredictorLoadError(f"cannot load {model_id}: {type(exc).__name__}: {exc}") from exc
    info = PredictorInfo(
        case=CASE,
        candidate=manifest.content_digest(),
        model_id=model_id,
        model_version=manifest.run.mlflow_model_version,
        input_schema=manifest.input_schema,
        output_schema=manifest.output_schema,
        preprocess_version=PREPROCESS_VERSIONS[model_id],
        max_batch=MAX_BATCH,
    )
    return NlpPredictor(info, scorer, float(threshold))
