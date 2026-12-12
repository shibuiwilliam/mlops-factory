"""Predictor for frozen anomaly candidates (U01; protocol in `interfaces/predictor.py`).

Input: one record per reading with exactly the six contract inputs (`Type` in L/M/H and five
finite numbers). Missing or extra fields, wrong types (bool, strings, None), NaN/Inf, an unknown
`Type` and more than `MAX_BATCH` records are rejected with `InvalidInput` before any inference.
Extreme but finite readings are scored (see `baseline.Z_CAP` and `iforest.FLOAT32_SAFE`).

Output per record: `{"anomaly_score": float, "threshold": float, "review_recommended": bool}`;
a larger score is more anomalous and `review_recommended == (anomaly_score >= threshold)`. The
threshold is the one frozen in the candidate's `inference_config`; nothing is re-fitted.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from mlops_factory.backends.matrix_backend import (
    OUTLIER_SCORE,
    ModelExpectation,
    check_legacy_record,
    open_backend,
)
from mlops_factory.backends.registry import InferenceBackend, RecordedBackend
from mlops_factory.canonical import CanonicalError, digest_bytes, digest_file, digest_json
from mlops_factory.cases.anomaly_demo import ALERT_RULE, CASE, SCORE_DIRECTION, iforest
from mlops_factory.cases.anomaly_demo import features as ft
from mlops_factory.cases.anomaly_demo.artifacts import ArtifactError, read_json
from mlops_factory.cases.anomaly_demo.models import MODEL_FILES, Scorer, load_scorer
from mlops_factory.contracts.manifests import CandidateManifest
from mlops_factory.interfaces.predictor import InvalidInput, PredictorInfo, PredictorLoadError

MAX_BATCH = 256
MODEL_ARTIFACT = "model/{file}"
PREPROCESS_ARTIFACT = "transform/preprocess.json"
THRESHOLD_ARTIFACT = "config/threshold.json"
WARMUP_RECORD = ft.EXAMPLE_RECORD
INPUT_SCHEMA: dict[str, Any] = {
    "schema_version": "factory.anomaly.input/v1",
    "fields": [
        {"name": ft.TYPE_COLUMN, "dtype": "category", "categories": list(ft.TYPE_CATEGORIES)},
        *({"name": c, "dtype": "float", "finite": True} for c in ft.NUMERIC_COLUMNS),
    ],
    "additional_fields": False,
    "max_batch": MAX_BATCH,
}
OUTPUT_SCHEMA: dict[str, Any] = {
    "schema_version": "factory.anomaly.output/v1",
    "fields": [
        {"name": "anomaly_score", "dtype": "float", "direction": SCORE_DIRECTION},
        {"name": "threshold", "dtype": "float"},
        {"name": "review_recommended", "dtype": "bool", "rule": ALERT_RULE},
    ],
}


class AnomalyPredictor:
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
            names = [k if isinstance(k, str) else repr(k) for k in rec]
            extra = sorted(set(names) - set(ft.INPUT_COLUMNS))
            if extra:
                errors.append({"index": i, "field": ",".join(extra), "error": "unexpected field"})
            row: dict[str, Any] = {}
            if ft.TYPE_COLUMN not in rec:
                errors.append({"index": i, "field": ft.TYPE_COLUMN, "error": "missing field"})
            else:
                t = rec[ft.TYPE_COLUMN]
                if not isinstance(t, str):
                    errors.append({"index": i, "field": ft.TYPE_COLUMN, "error": "must be a string"})
                elif t not in ft.TYPE_CATEGORIES:
                    errors.append(
                        {
                            "index": i,
                            "field": ft.TYPE_COLUMN,
                            "error": f"unknown category (known: {', '.join(ft.TYPE_CATEGORIES)})",
                        }
                    )
                else:
                    row[ft.TYPE_COLUMN] = str(t)
            for c in ft.NUMERIC_COLUMNS:
                if c not in rec:
                    errors.append({"index": i, "field": c, "error": "missing field"})
                elif rec[c] is None:
                    errors.append({"index": i, "field": c, "error": "missing value"})
                elif not ft.is_finite_number(rec[c]):
                    errors.append({"index": i, "field": c, "error": "must be a finite number"})
                else:
                    row[c] = float(rec[c])
            out.append(row)
        if errors:
            raise InvalidInput(errors)
        return out

    def predict(self, records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        rows = self.validate(records)
        if not rows:
            return []
        scores = self._scorer.score(ft.encode_records(rows))
        if not np.isfinite(scores).all():  # pragma: no cover - scores saturate by construction
            raise RuntimeError("model produced a non-finite anomaly score")
        t = self._threshold
        return [
            {"anomaly_score": float(s), "threshold": t, "review_recommended": bool(s >= t)} for s in scores
        ]

    def warmup(self) -> None:
        self.predict([WARMUP_RECORD])


BACKEND_KINDS = frozenset({"sklearn"})  # the kinds a candidate.v2 of this case may record


class BackendScorer:
    """The anomaly `Scorer` over an `InferenceBackend` (candidate.v2). The backend returns scikit-learn's
    `score_samples` (higher = more normal); here the readings are clipped to the float32-safe range and
    the sign is flipped so that a larger score is more anomalous, exactly as `iforest.score` does."""

    def __init__(self, backend: InferenceBackend) -> None:
        self._backend = backend

    def score(self, x: np.ndarray) -> np.ndarray:
        if x.shape[0] == 0:
            return np.zeros(0, dtype=np.float64)
        clipped = np.clip(x, -iforest.FLOAT32_SAFE, iforest.FLOAT32_SAFE)
        return np.asarray(-self._backend.predict(clipped), dtype=np.float64)


def _backend_scorer(recorded: RecordedBackend, bundle_dir: Path, model_id: str) -> Scorer:
    if model_id != "iforest":
        raise PredictorLoadError(f"the {recorded.kind!r} backend does not serve anomaly model {model_id!r}")
    # an isolation-forest score over the encoded row
    expect = ModelExpectation(OUTLIER_SCORE, len(ft.ENCODED_NAMES), tuple(ft.ENCODED_NAMES))
    return BackendScorer(
        open_backend("sklearn_tree", recorded, bundle_dir, allowed_kinds=BACKEND_KINDS, expect=expect)
    )


def _artifact(bundle_dir: Path, manifest: CandidateManifest, name: str) -> Path:
    entry = next((a for a in manifest.artifacts if a.path == name), None)
    if entry is None:
        raise PredictorLoadError(f"candidate has no artifact {name}")
    p = bundle_dir / "artifacts" / name
    if not p.is_file():
        raise PredictorLoadError(f"bundle is missing {name}")
    if digest_file(p) != entry.digest:
        raise PredictorLoadError(f"{name} does not match its digest in the candidate")
    return p


def load(bundle_dir: Path, manifest: CandidateManifest) -> AnomalyPredictor:
    """Load a verified bundle directory (R02 layout). Raises `PredictorLoadError`."""
    if manifest.case != CASE:
        raise PredictorLoadError(f"candidate is for case {manifest.case}, not {CASE}")
    if manifest.model_id not in MODEL_FILES:
        raise PredictorLoadError(f"unknown anomaly model {manifest.model_id!r}")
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
            raise PredictorLoadError(f"{rel} is not the schema this adapter serves")
    model_file, loader = MODEL_FILES[manifest.model_id]
    model_name = MODEL_ARTIFACT.format(file=model_file)
    try:
        spec = read_json(_artifact(bundle_dir, manifest, PREPROCESS_ARTIFACT))
        if spec != ft.spec():
            raise PredictorLoadError(
                f"bundle preprocessing {spec.get('version') if isinstance(spec, dict) else spec!r} "
                f"is not {ft.PREPROCESS_VERSION}"
            )
        frozen = read_json(_artifact(bundle_dir, manifest, THRESHOLD_ARTIFACT))
        cfg = manifest.inference_config
        threshold = cfg.get("threshold")
        if isinstance(threshold, bool) or not isinstance(threshold, int | float):
            raise PredictorLoadError("inference_config has no numeric threshold")
        if cfg.get("score_direction") != SCORE_DIRECTION or cfg.get("alert_rule") != ALERT_RULE:
            raise PredictorLoadError("inference_config score direction / alert rule is not supported")
        if not isinstance(frozen, dict) or frozen.get("threshold") != threshold:
            raise PredictorLoadError("config/threshold.json disagrees with the frozen threshold")
        entry = next((a for a in manifest.artifacts if a.path == model_name), None)
        if entry is None or entry.loader != loader:
            raise PredictorLoadError(f"candidate has no {loader} artifact {model_name}")
        trusted = tuple(t for t in entry.trusted_types if t in iforest.TRUSTED_TYPES)
        recorded = getattr(manifest, "inference_backend", None)  # candidate.v2 only
        if check_legacy_record(recorded):  # M5 candidates (no record): the legacy path, unchanged
            scorer = load_scorer(manifest.model_id, _artifact(bundle_dir, manifest, model_name), trusted)
        else:
            assert recorded is not None
            scorer = _backend_scorer(recorded, bundle_dir, manifest.model_id)
    except (ArtifactError, CanonicalError, OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise PredictorLoadError(f"cannot load {manifest.model_id}: {exc}") from exc
    info = PredictorInfo(
        case=CASE,
        candidate=manifest.content_digest(),
        model_id=manifest.model_id,
        model_version=manifest.run.mlflow_model_version,
        input_schema=manifest.input_schema,
        output_schema=manifest.output_schema,
        preprocess_version=ft.PREPROCESS_VERSION,
        max_batch=MAX_BATCH,
    )
    return AnomalyPredictor(info, scorer, float(threshold))
