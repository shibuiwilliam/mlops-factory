"""Candidate digest -> verified bundle -> case Predictor (S01).

    load_predictor(paths, "sha256:...")  ->  LoadedCandidate(predictor, manifest, bundle_dir, ...)

Steps, each of which refuses with `PredictorLoadError` (the server then does not start):

1. The candidate must be given as a digest (`sha256:<64 hex>`); aliases and paths are not resolved.
2. The frozen bundle is re-hashed with R02 (`require_intact_any`): the candidate document, every
   bundle member, no extra files, and the loader-specific file checks (no pickle, skops type
   allowlist, native booster formats). Any mismatch, missing artifact or unreadable bundle is a
   refusal. A candidate.v2 is also checked for its backend record (kind, library, version, format):
   `verify_candidate_any` re-validates the record against the model artifacts' loaders, and the case
   loader compares it with the backend it actually loads (`backends.open_backend` / `check_matches`): a
   mismatch, an unregistered kind, or a booster in a process that imported torch is a refusal, never a
   fallback. A candidate.v1 (the M5 documents, no record) takes the unchanged legacy path.
3. The loader is resolved only through `interfaces.predictor.LOADERS[manifest.case]` (no module
   path from CLI flags or environment variables) and called with the verified bundle directory.
4. The result must implement `Predictor`, and its `info` must describe exactly the frozen
   candidate: candidate digest, case, model id, numeric registry version and the input/output
   schema digests (a "signature mismatch" otherwise). A candidate without a numeric registry
   version is not served.
5. `warmup()` runs one representative inference (optional here: the online worker warms up in
   the background so that `/readyz` can report it; batch callers warm up in the loader).

Limits: verification and loading read the bundle at different moments; in the `native` profile
the same OS user could replace files in between (docs/design/10-security.md). Data lineage is
not re-hashed here (`data=False`): serving needs the bundle, not the training data.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from mlops_factory.canonical import is_digest
from mlops_factory.interfaces.predictor import (
    LOADERS,
    Predictor,
    PredictorInfo,
    PredictorLoadError,
    resolve_loader,
)
from mlops_factory.lineage.freeze import Candidate, bundle_object_digest, require_intact_any
from mlops_factory.objects import object_dir
from mlops_factory.paths import FactoryPaths

MAX_DETAIL_CHARS = 600


@dataclass(frozen=True)
class LoadedCandidate:
    candidate: str
    object_digest: str
    bundle_dir: Path
    manifest: Candidate
    predictor: Predictor
    warmed: bool


def _short(exc: BaseException) -> str:
    text = f"{type(exc).__name__}: {exc}"
    return text if len(text) <= MAX_DETAIL_CHARS else text[:MAX_DETAIL_CHARS] + "…"


def verified_bundle(paths: FactoryPaths, candidate: str) -> tuple[Candidate, str, Path]:
    """The candidate manifest (v1 or v2), its bundle object digest and directory, after R02
    verification."""
    if not is_digest(candidate):
        raise PredictorLoadError(
            f"{candidate!r} is not a candidate digest (sha256:<64 hex>); aliases and paths are not resolved"
        )
    try:
        manifest = require_intact_any(paths, candidate)
    except Exception as exc:  # any verification failure refuses the start
        raise PredictorLoadError(f"refused candidate {candidate}: {_short(exc)}") from exc
    obj = bundle_object_digest(manifest)
    return manifest, obj, object_dir(paths.objects, obj)


def check_predictor(predictor: object, manifest: Candidate) -> Predictor:
    """The loaded object must implement Predictor and describe exactly the frozen candidate."""
    if not isinstance(predictor, Predictor):
        raise PredictorLoadError(
            f"loader for case {manifest.case!r} returned {type(predictor).__name__}, which does not "
            "implement Predictor (info, validate, predict, warmup)"
        )
    try:
        info = predictor.info
    except Exception as exc:  # a predictor without readable info is not served
        raise PredictorLoadError(f"predictor info is unreadable: {_short(exc)}") from exc
    if not isinstance(info, PredictorInfo):
        raise PredictorLoadError(f"predictor info is a {type(info).__name__}, not PredictorInfo")
    expected: dict[str, object] = {
        "candidate": manifest.content_digest(),
        "case": manifest.case,
        "model_id": manifest.model_id,
        "model_version": manifest.run.mlflow_model_version,
        "input_schema": manifest.input_schema,
        "output_schema": manifest.output_schema,
    }
    mismatches = [
        f"{key}: predictor reports {getattr(info, key)!r}, candidate has {want!r}"
        for key, want in expected.items()
        if getattr(info, key) != want
    ]
    if mismatches:
        raise PredictorLoadError(
            "predictor does not match the frozen candidate (signature mismatch): " + "; ".join(mismatches)
        )
    version = info.model_version
    if not isinstance(version, int) or isinstance(version, bool) or version < 1:
        raise PredictorLoadError(
            f"candidate {expected['candidate']} has no numeric registry model version; "
            "only registered versions are served (aliases are never resolved at serving time)"
        )
    if not isinstance(info.max_batch, int) or isinstance(info.max_batch, bool) or info.max_batch < 1:
        raise PredictorLoadError(f"predictor max_batch must be a positive integer, got {info.max_batch!r}")
    return predictor


def warm_up(predictor: Predictor) -> None:
    try:
        predictor.warmup()
    except Exception as exc:  # a predictor that cannot warm up is not served
        # class name only: the warm-up example may be a real record (e.g. an SMS) from the bundle
        raise PredictorLoadError(f"warm-up failed ({type(exc).__name__})") from exc


def load_predictor(paths: FactoryPaths, candidate: str, *, warmup: bool = True) -> LoadedCandidate:
    """Verify the frozen bundle, build the case Predictor through LOADERS and (by default) warm it up."""
    manifest, obj, bundle_dir = verified_bundle(paths, candidate)
    case = manifest.case
    try:
        loader = resolve_loader(case)
    except PredictorLoadError:
        raise
    except Exception as exc:  # an unimportable loader refuses the start
        raise PredictorLoadError(
            f"loader {LOADERS.get(case)!r} for case {case!r} cannot be imported: {_short(exc)}"
        ) from exc
    try:
        predictor = loader(bundle_dir, manifest)
    except PredictorLoadError:
        raise
    except Exception as exc:  # any loader failure refuses the start
        raise PredictorLoadError(
            f"loader for case {case!r} failed on candidate {candidate}: {_short(exc)}"
        ) from exc
    checked = check_predictor(predictor, manifest)
    if warmup:
        warm_up(checked)
    return LoadedCandidate(
        candidate=candidate,
        object_digest=obj,
        bundle_dir=bundle_dir,
        manifest=manifest,
        predictor=checked,
        warmed=warmup,
    )
