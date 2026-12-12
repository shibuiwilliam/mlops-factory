"""Predictor interface shared by the case adapters (U01–U06), serving (S01) and batch (S03).

Fixed by the orchestrator before U01 and S01 were developed in parallel (ADR-0014). Online and
batch inference both call the same `Predictor.predict` on records validated by the same
`Predictor.validate`; nothing is re-fitted at inference time.
"""

from __future__ import annotations

import importlib
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

# case -> "module:function" with signature load(bundle_dir: Path, manifest: CandidateManifest) -> Predictor.
# `PredictorInfo.model_version` comes from `manifest.run.mlflow_model_version`.
# `bundle_dir` is the verified object-store directory of a frozen candidate (R02): it contains
# `candidate.json`, the schemas and `artifacts/...`. Entries are added by the orchestrator.
# The five M3 cases are registered up front (ADR-0034); until a case's predictor module exists,
# `resolve_loader` refuses it with PredictorLoadError.
LOADERS: dict[str, str] = {
    case: f"mlops_factory.cases.{case}.predictor:load"
    for case in (
        "anomaly_demo",
        "fraud_demo",
        "forecast_demo",
        "recommendation_demo",
        "vision_demo",
        "nlp_demo",
    )
}


class InvalidInput(ValueError):
    """Input rejected before inference. `errors` = [{"index": int, "field": str, "error": str}, ...]."""

    def __init__(self, errors: list[dict[str, Any]]) -> None:
        self.errors = errors
        super().__init__(
            "; ".join(f"[{e.get('index')}] {e.get('field')}: {e.get('error')}" for e in errors[:20])
        )


class PredictorLoadError(RuntimeError):
    """A bundle cannot be loaded (missing artifact, digest mismatch, disallowed loader...)."""


@dataclass(frozen=True)
class PredictorInfo:
    case: str
    candidate: str  # candidate digest "sha256:..."
    model_id: str
    model_version: int | None  # numeric registry version, never an alias
    input_schema: str  # digest of the input schema
    output_schema: str  # digest of the output schema
    preprocess_version: str
    max_batch: int = 256


@runtime_checkable
class Predictor(Protocol):
    @property
    def info(self) -> PredictorInfo: ...

    def validate(self, records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        """Normalized records, or raise InvalidInput (missing/extra fields, wrong types, NaN/Inf,
        unknown categories, too many records). Must not mutate the input."""
        ...

    def predict(self, records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        """Validate, then infer. One output per record, same order, deterministic, side-effect free."""
        ...

    def warmup(self) -> None:
        """Run one representative inference so the first real request is not slow."""
        ...


def resolve_loader(case: str) -> Callable[..., Predictor]:
    try:
        target = LOADERS[case]
    except KeyError:
        raise PredictorLoadError(f"no predictor loader registered for case {case!r}") from None
    module, _, fn = target.partition(":")
    try:
        mod = importlib.import_module(module)
    except ModuleNotFoundError as exc:
        # only the case's own adapter package missing means "not implemented yet"; any other
        # missing module (a wrong registration, a dependency) stays an import failure
        missing = exc.name or ""
        own = f"mlops_factory.cases.{case}"
        if module.startswith(own + ".") and missing in (module, own):
            raise PredictorLoadError(f"the predictor of case {case!r} is not implemented yet") from None
        raise
    loader = getattr(mod, fn, None)
    if not callable(loader):
        raise PredictorLoadError(f"{module} has no loader {fn!r}")
    return loader  # type: ignore[no-any-return]


class ToyPredictor:
    """Test double for serving/batch tests (not a model). Input {"x": float, "y": float};
    output {"score": x + y, "positive": score > 0}."""

    FIELDS = ("x", "y")

    def __init__(self, candidate: str = "sha256:" + "0" * 64, *, delay_s: float = 0.0) -> None:
        self._info = PredictorInfo(
            case="anomaly_demo",
            candidate=candidate,
            model_id="toy",
            model_version=1,
            input_schema="sha256:" + "1" * 64,
            output_schema="sha256:" + "2" * 64,
            preprocess_version="toy-1",
            max_batch=64,
        )
        self.delay_s = delay_s
        self.warmed = False

    @property
    def info(self) -> PredictorInfo:
        return self._info

    def validate(self, records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        if len(records) > self._info.max_batch:
            raise InvalidInput(
                [{"index": -1, "field": "*", "error": f"more than {self._info.max_batch} records"}]
            )
        errors: list[dict[str, Any]] = []
        out = []
        for i, r in enumerate(records):
            extra = set(r) - set(self.FIELDS)
            if extra:
                errors.append({"index": i, "field": ",".join(sorted(extra)), "error": "unexpected field"})
            row = {}
            for f in self.FIELDS:
                v = r.get(f)
                if isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(float(v)):
                    errors.append({"index": i, "field": f, "error": "must be a finite number"})
                else:
                    row[f] = float(v)
            out.append(row)
        if errors:
            raise InvalidInput(errors)
        return out

    def predict(self, records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        rows = self.validate(records)
        if self.delay_s:
            import time

            time.sleep(self.delay_s)
        return [{"score": r["x"] + r["y"], "positive": r["x"] + r["y"] > 0} for r in rows]

    def warmup(self) -> None:
        self.predict([{"x": 0.0, "y": 0.0}])
        self.warmed = True


def load_toy(bundle_dir: Path, manifest: Any) -> ToyPredictor:
    return ToyPredictor(candidate=getattr(manifest, "content_digest", lambda: "sha256:" + "0" * 64)())
