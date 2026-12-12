"""Predictor for frozen recommendation candidates (U04; protocol in `interfaces/predictor.py`).

Input and output are exactly `interfaces/cases.py` for `recommendation` (the bundle's schemas are
those documents). A record is `{customer_id, country, as_of, k, history}`; `history` holds the
customer's own invoice lines before `as_of`, uncleaned (rules R1–R3). Rejected with
`InvalidInput` before any inference (record index, field and a message without the value):
a non-list input or more than `MAX_BATCH` records, a record that is not an object, missing or
extra fields, `customer_id` / `country` that are not a string of 1..64 characters or null,
`as_of` that is not a UTC time string, `k` that is not an integer (bools are not) in 1..50, a
history that is not a JSON list (a tuple is not), longer than `RECO_MAX_HISTORY_LINES`, with an
entry that is not an object with exactly the five line fields of the declared types, an entry at
or after `as_of` (a future line: a leak) or entries out of `(invoice_date, invoice_no)` order, and
a non-empty history with a null `customer_id` (a history is a customer's own lines; rule R3 sends
an unknown customer with an empty history). Quantities and prices may be zero or negative: those
lines are data that the cleaning policy excludes.

Output per record: `{"items": list[str], "scores": list[float], "fallback": str}` (see
`models.Ranker.recommend`, which checks the declared output constraints before returning).
Nothing is re-fitted; equal requests give equal outputs.

`load` refuses a candidate whose frozen transform code digest (`predictor_code_digest`: every
module this Predictor executes) differs from the code that would serve it: a code change never
silently changes what a frozen candidate serves; freeze again instead.
"""

from __future__ import annotations

import importlib
import math
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from mlops_factory.backends.matrix_backend import (
    MATRIX_SCORES,
    ModelExpectation,
    check_legacy_record,
    open_backend,
)
from mlops_factory.backends.numpy_backend import ranker_of
from mlops_factory.backends.registry import InferenceBackend, RecordedBackend
from mlops_factory.canonical import CanonicalError, digest_bytes, digest_file, digest_json
from mlops_factory.cases.recommendation_demo import CASE, cleaning
from mlops_factory.cases.recommendation_demo.artifacts import ArtifactError, read_json
from mlops_factory.cases.recommendation_demo.data import weights
from mlops_factory.cases.recommendation_demo.models import (
    FAMILIES,
    LOADER,
    MODEL_FILE,
    NO_USABLE_HISTORY,
    NONE,
    PREPROCESS_VERSION,
    TIE_BREAK,
    UNKNOWN_CUSTOMER,
    ModelError,
    Ranker,
    digest_of_catalog,
    load_ranker,
    preprocess_digest,
    preprocess_spec,
    ranking_doc,
)
from mlops_factory.contracts.manifests import CandidateManifest
from mlops_factory.interfaces.cases import (
    MAX_BATCH,
    RECO_MAX_HISTORY_LINES,
    RECO_MAX_K,
    TimeFormatError,
    input_schema,
    output_schema,
    parse_time,
)
from mlops_factory.interfaces.predictor import InvalidInput, PredictorInfo, PredictorLoadError

INPUT_SCHEMA: dict[str, Any] = input_schema(CASE)
OUTPUT_SCHEMA: dict[str, Any] = output_schema(CASE)
FIELDS: tuple[str, ...] = tuple(f["name"] for f in INPUT_SCHEMA["fields"])
LINE_FIELDS: tuple[str, ...] = ("invoice_no", "invoice_date", "stock_code", "quantity", "unit_price")
MAX_CHARS = 64
MAX_HISTORY_ERRORS = 5  # per record; the rest of a bad history is not described
MODEL_ARTIFACT = f"model/{MODEL_FILE}"
PREPROCESS_ARTIFACT = "transform/preprocess.json"
RANKING_ARTIFACT = "config/ranking.json"
WARMUP_AS_OF = "2011-01-01T00:00:00.000000Z"


def _is_int(value: object) -> bool:
    return isinstance(value, int | np.integer) and not isinstance(value, bool | np.bool_)


def _is_number(value: object) -> bool:
    if isinstance(value, bool | np.bool_) or not isinstance(value, int | float | np.integer | np.floating):
        return False
    try:
        return math.isfinite(float(value))
    except (OverflowError, ValueError):
        return False


def _short_text(value: object, *, nullable: bool) -> str | None:
    """Raises ValueError (message without the value) unless a 1..64 character string (or null)."""
    if value is None and nullable:
        return None
    if not isinstance(value, str):
        raise ValueError("must be a string" + (" or null" if nullable else ""))
    if not value or len(value) > MAX_CHARS:
        raise ValueError(f"must have 1..{MAX_CHARS} characters")
    return value


def history_input(
    lines: Sequence[tuple[str, datetime, str, int, float]], index: Mapping[str, int]
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """(catalog idx ascending, weights, excluded counts) of a validated history: the cleaning
    policy, then the catalog, then log1p(distinct invoices per item) (as `data.subject_histories`)."""
    invoices: dict[int, set[str]] = {}
    excluded = dict.fromkeys((*cleaning.LINE_REASONS, cleaning.OUTSIDE_CATALOG), 0)
    for invoice_no, _when, code, qty, price in lines:
        reason = cleaning.line_reason(invoice_no, code, qty, price)
        if reason != cleaning.KEPT:
            excluded[reason] += 1
            continue
        j = index.get(code)
        if j is None:
            excluded[cleaning.OUTSIDE_CATALOG] += 1
            continue
        invoices.setdefault(j, set()).add(invoice_no)
    idx = np.array(sorted(invoices), dtype=np.int64)
    counts = np.array([len(invoices[j]) for j in idx], dtype=np.int64)
    return idx, weights(counts), excluded


class RecommendationPredictor:
    def __init__(self, info: PredictorInfo, ranker: Ranker) -> None:
        self._info = info
        self._ranker = ranker
        self._index = ranker.catalog.index()

    @property
    def info(self) -> PredictorInfo:
        return self._info

    @property
    def ranker(self) -> Ranker:
        return self._ranker

    @property
    def catalog(self) -> list[str]:
        return [str(c) for c in self._ranker.catalog.codes]

    # ------------------------------------------------------------------ validation

    def _history(
        self, i: int, value: object, as_of: datetime | None, errors: list[dict[str, Any]]
    ) -> list[Any]:
        def bad(msg: str) -> None:
            errors.append({"index": i, "field": "history", "error": msg})

        if not isinstance(value, list):
            bad("must be a list of invoice lines")
            return []
        if len(value) > RECO_MAX_HISTORY_LINES:
            bad(f"more than {RECO_MAX_HISTORY_LINES} lines")
            return []
        out: list[tuple[str, datetime, str, int, float]] = []
        problems = 0
        prev: tuple[datetime, str] | None = None
        for j, entry in enumerate(value):
            if problems >= MAX_HISTORY_ERRORS:
                break
            msgs: list[str] = []
            if not isinstance(entry, Mapping):
                msgs.append("must be an object")
            else:
                names = {k if isinstance(k, str) else repr(k) for k in entry}
                if names - set(LINE_FIELDS):
                    msgs.append("unexpected field")
                for name in LINE_FIELDS:
                    if name not in entry:
                        msgs.append(f"{name}: missing field")
                inv, code = entry.get("invoice_no"), entry.get("stock_code")
                for name, v in (("invoice_no", inv), ("stock_code", code)):
                    if name in entry and (not isinstance(v, str) or not v):
                        msgs.append(f"{name} must be a non-empty string")
                when: datetime | None = None
                if "invoice_date" in entry:
                    try:
                        when = parse_time(entry["invoice_date"])
                    except TimeFormatError:
                        msgs.append("invoice_date must be a UTC time string YYYY-MM-DDTHH:MM:SS[.ffffff]Z")
                qty, price = entry.get("quantity"), entry.get("unit_price")
                if "quantity" in entry and not _is_int(qty):
                    msgs.append("quantity must be an integer")
                if "unit_price" in entry and not _is_number(price):
                    msgs.append("unit_price must be a finite number")
                if when is not None and as_of is not None and when >= as_of:
                    msgs.append("invoice_date is not before as_of (a future line)")
                if not msgs:
                    assert when is not None and isinstance(inv, str) and isinstance(code, str)
                    key = (when, inv)
                    if prev is not None and key < prev:
                        msgs.append("lines are not ascending by (invoice_date, invoice_no)")
                    prev = key
                    out.append((inv, when, code, int(qty), float(price)))  # type: ignore[arg-type]
            if msgs:
                problems += 1
                bad(f"entry {j}: " + "; ".join(msgs))
        return out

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
            extra = sorted(set(names) - set(FIELDS))
            if extra:
                errors.append({"index": i, "field": ",".join(extra)[:200], "error": "unexpected field"})
            for name in FIELDS:
                if name not in rec:
                    errors.append({"index": i, "field": name, "error": "missing field"})
            row: dict[str, Any] = {}
            for name in ("customer_id", "country"):
                if name in rec:
                    try:
                        row[name] = _short_text(rec[name], nullable=True)
                    except ValueError as exc:
                        errors.append({"index": i, "field": name, "error": str(exc)})
            as_of: datetime | None = None
            if "as_of" in rec:
                try:
                    as_of = parse_time(rec["as_of"])
                    row["as_of"] = as_of
                except TimeFormatError:
                    errors.append(
                        {
                            "index": i,
                            "field": "as_of",
                            "error": "must be a UTC time string YYYY-MM-DDTHH:MM:SS[.ffffff]Z",
                        }
                    )
            if "k" in rec:
                k = rec["k"]
                if not _is_int(k):
                    errors.append({"index": i, "field": "k", "error": "must be an integer"})
                elif not 1 <= int(k) <= RECO_MAX_K:
                    errors.append({"index": i, "field": "k", "error": f"out of range 1..{RECO_MAX_K}"})
                else:
                    row["k"] = int(k)
            if "history" in rec:
                row["history"] = self._history(i, rec["history"], as_of, errors)
                if "customer_id" in row and row["customer_id"] is None and rec["history"]:
                    errors.append(
                        {
                            "index": i,
                            "field": "history",
                            "error": "a history needs a customer_id (null = unknown)",
                        }
                    )
            out.append(row)
        if errors:
            raise InvalidInput(errors)
        return out

    # ------------------------------------------------------------------ inference

    def recommend_one(self, row: Mapping[str, Any]) -> dict[str, Any]:
        idx, w, _excluded = history_input(row["history"], self._index)
        if row["customer_id"] is None:
            reason = UNKNOWN_CUSTOMER
        elif idx.size == 0:
            reason = NO_USABLE_HISTORY
        else:
            reason = NONE
        return self._ranker.recommend(idx, w, row["k"], reason)

    def predict(self, records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        return [self.recommend_one(r) for r in self.validate(records)]

    def warmup_record(self) -> dict[str, Any]:
        """A made-up request (not a data row) that exercises the personal scoring path."""
        code = self.catalog[int(self._ranker.catalog.popularity.argmax())]
        line = {
            "invoice_no": "warmup-1",
            "invoice_date": "2010-12-31T00:00:00.000000Z",
            "stock_code": code,
            "quantity": 1,
            "unit_price": 1.0,
        }
        return {"customer_id": "warmup", "country": None, "as_of": WARMUP_AS_OF, "k": 10, "history": [line]}

    def warmup(self) -> None:
        self.predict([self.warmup_record()])


# ----------------------------------------------------------------------------- loading


TRANSFORM_NAME = "recommendation-history"
# every module whose code runs when this Predictor validates and ranks a request
PREDICTOR_MODULES: tuple[str, ...] = (
    # the matrix scoring of a candidate.v2 (`numpy` backend); the plumbing around it is NOT pinned
    "mlops_factory.backends.numpy_backend",
    "mlops_factory.canonical",
    "mlops_factory.cases.recommendation_demo",
    "mlops_factory.cases.recommendation_demo.artifacts",
    "mlops_factory.cases.recommendation_demo.cleaning",
    "mlops_factory.cases.recommendation_demo.data",
    "mlops_factory.cases.recommendation_demo.models",
    "mlops_factory.cases.recommendation_demo.predictor",
    "mlops_factory.interfaces.cases",
)
# imported for types and error classes only, or plumbing that selects, verifies and loads but computes no
# score (registry bookkeeping, bundle reading and the thread limit): they cannot change an output
TYPE_ONLY_MODULES: tuple[str, ...] = (
    "mlops_factory.backends.matrix_backend",
    "mlops_factory.backends.registry",
    "mlops_factory.contracts.manifests",
    "mlops_factory.interfaces.predictor",
)


def predictor_code_files() -> dict[str, Path]:
    out: dict[str, Path] = {}
    for name in PREDICTOR_MODULES:
        origin = getattr(importlib.import_module(name), "__file__", None)
        if origin is None:  # pragma: no cover - every module is a source file
            raise PredictorLoadError(f"{name} has no source file")
        out[name] = Path(origin)
    return out


def code_digest_of(files: Mapping[str, Path]) -> str:
    """Digest of module contents by module name (paths are not part of it)."""
    return digest_json({name: digest_file(path) for name, path in sorted(files.items())})


def predictor_code_digest() -> str:
    """The `code_digest` of the candidate's `recommendation-history` transform."""
    return code_digest_of(predictor_code_files())


BACKEND_KINDS = frozenset({"numpy"})  # the kinds a candidate.v2 of this case may record


class BackendRanker(Ranker):
    """A `Ranker` whose personal scores come from an `InferenceBackend` (candidate.v2). Everything else
    (catalog, popularity, fallbacks, the total tie-break, `check_ranking`) is the unchanged `Ranker`; only
    `personal_scores` is delegated: the history becomes one dense weight row, the backend scores it."""

    _backend: InferenceBackend

    @classmethod
    def over(cls, ranker: Ranker, backend: InferenceBackend) -> BackendRanker:
        out = cls(ranker.model_id, ranker.catalog, sim=ranker.sim, components=ranker.components)
        object.__setattr__(out, "_backend", backend)
        return out

    def personal_scores(self, idx: np.ndarray, w: np.ndarray) -> np.ndarray:
        dense = np.zeros((1, self.catalog.size), dtype=np.float64)
        dense[0, idx] = w
        return np.asarray(self._backend.predict(dense)[0], dtype=np.float64)


def _backend_ranker(recorded: RecordedBackend, bundle_dir: Path, model_id: str) -> Ranker:
    """The v2 ranker: ONE read of the model (the backend's, from the digest-verified bytes) gives the
    catalog, popularity, fallbacks and scores; nothing is read again from the path."""
    expect = ModelExpectation(MATRIX_SCORES)  # (n, catalog) scores; the catalog is checked below
    backend = open_backend(
        "recommendation_matrix", recorded, bundle_dir, allowed_kinds=BACKEND_KINDS, expect=expect
    )
    ranker = ranker_of(backend)
    if ranker.model_id != model_id:
        raise PredictorLoadError("the bundled model is not the candidate's model")
    return BackendRanker.over(ranker, backend)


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


def load(bundle_dir: Path, manifest: CandidateManifest) -> RecommendationPredictor:
    """Load a verified bundle directory (R02 layout). Raises `PredictorLoadError`."""
    if manifest.case != CASE:
        raise PredictorLoadError(f"candidate is for case {manifest.case}, not {CASE}")
    if manifest.model_id not in FAMILIES:
        raise PredictorLoadError(f"unknown recommendation model {manifest.model_id!r}")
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
    ref = next((t for t in manifest.transforms if t.name == TRANSFORM_NAME), None)
    if ref is None or ref.version != PREPROCESS_VERSION or ref.params_digest != preprocess_digest():
        raise PredictorLoadError(f"candidate has no {TRANSFORM_NAME} transform of {PREPROCESS_VERSION}")
    if ref.code_digest != predictor_code_digest():
        raise PredictorLoadError(
            "the recommendation predictor code changed since this candidate was frozen "
            f"({', '.join(PREDICTOR_MODULES)}); freeze it again"
        )
    try:
        spec = read_json(_artifact(bundle_dir, manifest, PREPROCESS_ARTIFACT))
        if spec != preprocess_spec():
            raise PredictorLoadError(f"bundle preprocessing is not {PREPROCESS_VERSION}")
        entry = next((a for a in manifest.artifacts if a.path == MODEL_ARTIFACT), None)
        if entry is None or entry.loader != LOADER:
            raise PredictorLoadError(f"candidate has no {LOADER} artifact {MODEL_ARTIFACT}")
        recorded = getattr(manifest, "inference_backend", None)  # candidate.v2 only
        if check_legacy_record(recorded):  # M5 candidates (no record): the legacy ranker, unchanged
            ranker = load_ranker(manifest.model_id, _artifact(bundle_dir, manifest, MODEL_ARTIFACT))
        else:
            assert recorded is not None
            ranker = _backend_ranker(recorded, bundle_dir, manifest.model_id)
        frozen = read_json(_artifact(bundle_dir, manifest, RANKING_ARTIFACT))
        cfg = manifest.inference_config
        size, digest = cfg.get("catalog_size"), cfg.get("catalog_digest")
        if isinstance(size, bool) or not isinstance(size, int) or not isinstance(digest, str):
            raise PredictorLoadError("inference_config needs catalog_size (int) and catalog_digest (str)")
        if size != ranker.catalog.size or digest != digest_of_catalog(ranker):
            raise PredictorLoadError("inference_config catalog does not match the bundled model")
        if frozen != ranking_doc(ranker) or cfg.get("tie_break") != TIE_BREAK:
            raise PredictorLoadError("config/ranking.json disagrees with the bundled model")
    except (ArtifactError, ModelError, CanonicalError, OSError, ValueError, KeyError, TypeError) as exc:
        raise PredictorLoadError(f"cannot load {manifest.model_id}: {exc}") from exc
    info = PredictorInfo(
        case=CASE,
        candidate=manifest.content_digest(),
        model_id=manifest.model_id,
        model_version=manifest.run.mlflow_model_version,
        input_schema=manifest.input_schema,
        output_schema=manifest.output_schema,
        preprocess_version=PREPROCESS_VERSION,
        max_batch=MAX_BATCH,
    )
    return RecommendationPredictor(info, ranker)
