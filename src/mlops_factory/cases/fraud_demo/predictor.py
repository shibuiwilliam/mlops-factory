"""Predictor for frozen fraud candidates (U02; protocol in `interfaces/predictor.py`).

Input: exactly `interfaces.cases.input_schema("fraud_demo")` — one transaction (`tx_time`, `customer_id`,
`terminal_id`, `amount`) and the as-of `customer_history` / `terminal_history` built by rules H1–H3.
`requests.parse_records` rejects, with the record index and field, before any inference: extra or
missing fields, wrong types (bool, strings for numbers, None), NaN/Inf or negative amounts, invalid
times, ids longer than 64 characters, more than `MAX_BATCH` records or `FRAUD_MAX_HISTORY` entries,
history entries outside `[tx_time - 30 days, tx_time)` or not ascending, a label without its
observation time (or the reverse), a label observed after `tx_time` (a leak) or before its own
transaction.

Features are computed from the request alone (`features.entry_aggregates` + `features.assemble`),
the same encoding the pipeline computes vectorized; nothing is fitted at inference time.

Output per record: exactly `output_schema("fraud_demo")`: `fraud_score` (float, larger = more likely
fraud), the frozen `threshold`, `review_recommended == (fraud_score >= threshold)` and `policy`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from mlops_factory.backends.matrix_backend import (
    PROBABILITY,
    ModelExpectation,
    check_legacy_record,
    open_backend,
)
from mlops_factory.backends.registry import InferenceBackend, RecordedBackend
from mlops_factory.canonical import CanonicalError, digest_bytes, digest_file, digest_json
from mlops_factory.cases.fraud_demo import CASE, POLICY, models
from mlops_factory.cases.fraud_demo import features as ft
from mlops_factory.cases.fraud_demo import requests as rq
from mlops_factory.cases.fraud_demo.artifacts import ArtifactError, read_json
from mlops_factory.contracts.manifests import CandidateManifest, CandidateManifestV2
from mlops_factory.interfaces.cases import FRAUD_SCORE_DIRECTION, MAX_BATCH, input_schema, output_schema
from mlops_factory.interfaces.predictor import PredictorInfo, PredictorLoadError

MODEL_ARTIFACT = "model/{file}"
PREPROCESS_ARTIFACT = "transform/preprocess.json"
THRESHOLD_ARTIFACT = "config/threshold.json"
WARMUP_RECORD = ft.EXAMPLE_RECORD
INPUT_SCHEMA: dict[str, Any] = input_schema(CASE)
OUTPUT_SCHEMA: dict[str, Any] = output_schema(CASE)


def features_of_records(records: Sequence[Mapping[str, Any]], max_batch: int = MAX_BATCH) -> np.ndarray:
    """The feature matrix of validated requests (raises `InvalidInput`)."""
    parsed = rq.parse_records(records, max_batch)
    return features_of_parsed(parsed)


def features_of_parsed(parsed: Sequence[rq.Parsed]) -> np.ndarray:
    if not parsed:
        return np.zeros((0, len(ft.FEATURE_NAMES)), dtype=np.float64)
    t_us = np.array([p.t_us for p in parsed], dtype=np.int64)
    agg = ft.entry_aggregates(t_us, {g: [p.sides[g] for p in parsed] for g in ft.GROUPS})
    return ft.assemble(np.array([p.amount for p in parsed], dtype=np.float64), t_us, agg)


class FraudPredictor:
    def __init__(self, info: PredictorInfo, scorer: models.Scorer, threshold: float) -> None:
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
        parsed = rq.parse_records(records, self._info.max_batch)
        return [rq.normalized(r, p) for r, p in zip(records, parsed, strict=True)]

    def predict(self, records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        parsed = rq.parse_records(records, self._info.max_batch)
        if not parsed:
            return []
        scores = self._scorer.score(features_of_parsed(parsed))
        if not np.isfinite(scores).all():  # pragma: no cover - features are finite, scores bounded
            raise RuntimeError("model produced a non-finite fraud score")
        t = self._threshold
        return [
            {"fraud_score": float(s), "threshold": t, "review_recommended": bool(s >= t), "policy": POLICY}
            for s in scores.tolist()
        ]

    def warmup(self) -> None:
        self.predict([WARMUP_RECORD])


BACKEND_KINDS = frozenset({"sklearn", "xgboost", "lightgbm"})  # the kinds a candidate.v2 may record


class BackendScorer:
    """The fraud `Scorer` over an `InferenceBackend` (candidate.v2): the backend maps the feature matrix
    to P(fraud); the Predictor keeps the threshold, the policy and the output schema."""

    def __init__(self, backend: InferenceBackend) -> None:
        self._backend = backend

    def score(self, x: np.ndarray) -> np.ndarray:
        if x.shape[0] == 0:
            return np.zeros(0, dtype=np.float64)
        return np.asarray(self._backend.predict(x), dtype=np.float64)


def _backend_scorer(recorded: RecordedBackend, bundle_dir: Path, model_id: str) -> models.Scorer:
    if recorded.kind == "sklearn":
        if model_id not in (models.LOGREG, models.HGB):
            raise PredictorLoadError(f"the sklearn backend does not serve fraud model {model_id!r}")
        family = "sklearn_linear" if model_id == models.LOGREG else "sklearn_tree"
    else:
        family = recorded.kind  # xgboost / lightgbm: the model ids are decided by M02
    # P(fraud) over the fraud feature row
    expect = ModelExpectation(PROBABILITY, len(ft.FEATURE_NAMES), tuple(ft.FEATURE_NAMES))
    return BackendScorer(
        open_backend(family, recorded, bundle_dir, allowed_kinds=BACKEND_KINDS, expect=expect)
    )


def _artifact(bundle_dir: Path, manifest: CandidateManifest | CandidateManifestV2, name: str) -> Path:
    entry = next((a for a in manifest.artifacts if a.path == name), None)
    if entry is None:
        raise PredictorLoadError(f"candidate has no artifact {name}")
    p = bundle_dir / "artifacts" / name
    if not p.is_file():
        raise PredictorLoadError(f"bundle is missing {name}")
    if digest_file(p) != entry.digest:
        raise PredictorLoadError(f"{name} does not match its digest in the candidate")
    return p


def load(bundle_dir: Path, manifest: CandidateManifest | CandidateManifestV2) -> FraudPredictor:
    """Load a verified bundle directory (R02 layout). Raises `PredictorLoadError`."""
    if manifest.case != CASE:
        raise PredictorLoadError(f"candidate is for case {manifest.case}, not {CASE}")
    recorded = getattr(manifest, "inference_backend", None)  # candidate.v2 only
    legacy = check_legacy_record(recorded)  # M5 candidates (no record): the legacy path, unchanged
    booster = not legacy and recorded is not None and recorded.kind in ("xgboost", "lightgbm")
    if legacy and manifest.model_id in models.BOOSTERS:
        raise PredictorLoadError(
            f"{manifest.model_id} is a native booster: it needs a candidate.v2 backend record"
        )
    if booster:
        assert recorded is not None
        # a known model id must be the booster of that library (hgb-weighted cannot be served by xgboost);
        # the backend itself verifies that the file is a model of its library, with the recorded digest
        if manifest.model_id in models.MODEL_FILES and manifest.model_id != recorded.kind:
            raise PredictorLoadError(
                f"candidate model {manifest.model_id!r} cannot be served by the {recorded.kind!r} backend"
            )
    elif manifest.model_id not in models.MODEL_FILES:
        raise PredictorLoadError(f"unknown fraud model {manifest.model_id!r}")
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
            raise PredictorLoadError(f"{rel} is not the interfaces/cases.py schema this adapter serves")
    model_file, loader = models.MODEL_FILES[manifest.model_id] if not booster else ("", "")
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
        if cfg.get("score_direction") != FRAUD_SCORE_DIRECTION or cfg.get("policy") != POLICY:
            raise PredictorLoadError("inference_config score direction / policy is not supported")
        cap = cfg.get("daily_review_cap")
        if isinstance(cap, bool) or not isinstance(cap, int) or cap < 1:
            raise PredictorLoadError("inference_config has no daily_review_cap")
        if not isinstance(frozen, dict) or frozen.get("threshold") != threshold:
            raise PredictorLoadError("config/threshold.json disagrees with the frozen threshold")
        if frozen.get("daily_review_cap") != cap:
            raise PredictorLoadError("config/threshold.json disagrees with the frozen daily review cap")
        if legacy:
            entry = next((a for a in manifest.artifacts if a.path == model_name), None)
            if entry is None or entry.loader != loader:
                raise PredictorLoadError(f"candidate has no {loader} artifact {model_name}")
            trusted = tuple(t for t in entry.trusted_types if t in models.TRUSTED_TYPES[manifest.model_id])
            scorer = models.load_scorer(
                manifest.model_id, _artifact(bundle_dir, manifest, model_name), trusted
            )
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
    return FraudPredictor(info, scorer, float(threshold))
