"""Batch inference worker: chunks, checkpoints, resume and atomic publishing (S03).

    run_batch(paths, BatchRequest(case, candidate, input_path, release_id=None, chunk_rows=1000))
        -> BatchResult(job_key, state, rows, failed_rows, output_manifest, failed_manifest, resumed)

Implements `interfaces/batch.py` (`BATCH_RUNNER`). Docs: docs/dev/adr/0028-batch-inference.md.

1. Request checks (S05: a `release_id` must be a recorded release of the case and of the
   request's candidate, `check_release`), then the input (`job.read_input`: digest of the parsed
   bytes, unique string `row_id`). The candidate is verified and its Predictor built and warmed
   up by the serving loader (`serving.loader.load_predictor`): the same `Predictor.predict` as
   online, nothing re-fitted. The output columns and their types come from the bundle's `schema/output.json`
   (`output_spec`; a bundle without a usable one is refused, types are never inferred). The
   tolerance is the case's `deployment.yaml` `batch_max_failed_row_rate`. `code_digest` names
   the code that scores and encodes rows.
2. The job key and the chunk plan (`job.plan_job`); the job is created, returned (final), ended
   (an accepted cancel) or taken over (crashed or failed earlier) in the ledger
   (`job.BatchStore.claim`).
3. Resume reconciliation (owner only): temporary and unreferenced chunk files are removed, a
   `written` chunk is discarded, a `committed` chunk is reused only if its file still has the
   recorded digest; staging directories of earlier attempts are removed; a published or rejected
   directory of this (not final) job is moved to `.factory/quarantine/batch/`.
4. Each pending chunk, in order: rows `[first, first + n)` become records (`to_pylist`, the
   `row_id` column removed) and are scored in sub-batches of `info.max_batch`. A record the
   Predictor rejects (`InvalidInput` with its index) is not scored: it goes to the failed rows
   with its row id, the field (if the input schema declares it) and an error code, never its
   value. Every output must have exactly the declared fields, each value of exactly the declared
   type (no conversion; `list[str]` / `list[float]` are lists whose every element has exactly
   that type, stored as Arrow list<string> / list<double>, U04); otherwise the job fails. The
   chunk's Parquet (`row_id` + the output fields) is written to a temporary name, fsynced,
   renamed and its digest recorded (`written`), then re-read and `committed`.
5. When every chunk is committed, everything is staged first: for a job over the tolerance the
   failed-rows manifest (`reports/batch-rejected/.staging-<key>-<tag>/`), otherwise the output
   (the chunk files concatenated in order), the failed-rows manifest and the final manifest
   (`reports/batch/.staging-<key>-<tag>/`), all fsynced. Then one ledger transaction decides
   (`BatchStore.finish`): `cancelled` if a cancel was accepted, else `tolerance_exceeded` or
   `completed` with the digests of the staged files. Only after that commit does `settle` move
   the staged directory into place (`reports/batch/<key>/` or `reports/batch-rejected/<key>/`).

Invariant: `reports/batch/<key>/` exists only for a job whose ledger state is `completed`. The
only code that creates it is `settle`, under the ledger write lock, for a completed job and from
a staging directory whose digests match the ledger; `settle` moves any published directory of a
job that is not completed to the quarantine (evidence is kept, never deleted). `settle` runs at
the end of every run, at the start of a resumed one, and in `run_batch` (final jobs),
`cancel_batch` and `describe_job`, so a crash between the commit and the move is completed later
and leftover checkpoints and staging of a final job are removed (idempotent).

Crash points (`FACTORY_CRASH_AT`): `batch_mid_chunk` (half of a chunk file written),
`batch_before_commit` (chunk `written`, not committed), `batch_after_commit`,
`batch_before_publish` (everything staged, the ledger has not decided), `batch_after_publish`
(the ledger says completed or tolerance_exceeded; the staging directory is not moved yet).

A job that raises after the claim ends `failed` (resumable, error code in `last_error`); an
invalid request raises `BatchRequestError`, a refused bundle `PredictorLoadError`, a job owned by
another live process `BatchInProgress`, a published output that no longer matches its ledger
record `BatchIntegrityError`. Nothing from the input except row ids reaches the ledger, the
manifests or the log.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import math
import os
import shutil
import sys
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import ValidationError

from mlops_factory.canonical import canonical_bytes, digest_bytes, digest_file, digest_json, is_digest
from mlops_factory.caseids import ACTIVE_CASES as CASES
from mlops_factory.control.crash import crash_point
from mlops_factory.interfaces.batch import BatchRequest, BatchResult, BatchState
from mlops_factory.interfaces.predictor import LOADERS, InvalidInput, Predictor, PredictorLoadError
from mlops_factory.paths import FactoryPaths
from mlops_factory.serving.loader import LoadedCandidate, load_predictor

from .job import (
    FINAL_STATES,
    IDENTIFIER,
    JOB_KEY,
    MAX_CHUNK_ROWS,
    ROW_ID,
    BatchError,
    BatchInput,
    BatchIntegrityError,
    BatchManifest,
    BatchRequestError,
    BatchStore,
    ChunkState,
    FailedRowsManifest,
    JobPlan,
    JobRecord,
    LostOwnership,
    load_job,
    plan_job,
    read_input,
)

log = logging.getLogger("mlops_factory.batch")

BATCH_DIR = Path(__file__).parent
OUTPUT_CODE_FILES = ("job.py", "run.py")  # the modules of this package whose code decides the output bytes

CRASH_MID_CHUNK = "batch_mid_chunk"
CRASH_BEFORE_COMMIT = "batch_before_commit"
CRASH_AFTER_COMMIT = "batch_after_commit"
CRASH_BEFORE_PUBLISH = "batch_before_publish"
CRASH_AFTER_PUBLISH = "batch_after_publish"

MANIFEST_SCHEMA = "factory.batch.manifest/v1"
FAILED_SCHEMA = "factory.batch.failed_rows/v1"
MANIFEST_NAME, OUTPUT_NAME, FAILED_NAME = "manifest.json", "output.parquet", "failed_rows.json"
STAGING_PREFIX = ".staging-"
INT64_MIN, INT64_MAX = -(2**63), 2**63 - 1

# InvalidInput error text -> code (first match). The text itself is untrusted and never stored.
# `not_finite_number` is refined with the record's value (`_refine_code`): a value that is not a
# number at all is `wrong_type`, a missing one `missing_value`.
ERROR_CODES: tuple[tuple[str, str], ...] = (
    ("unexpected field", "unexpected_field"),
    ("missing field", "missing_field"),
    ("missing value", "missing_value"),
    ("unknown category", "unknown_category"),
    ("must be an object", "not_an_object"),
    ("finite", "not_finite_number"),
    ("must be a", "wrong_type"),
)
# dtype in the bundle's output schema -> the one value type it stores (no conversion). The list
# dtypes are exactly those of `interfaces/cases.py` (`list[str]`, `list[float]`, U04): a list whose
# every element has the element type, stored as Arrow list<string> / list<double>.
OUTPUT_KINDS: dict[str, str] = {
    **dict.fromkeys(("float", "float32", "float64", "double", "number"), "float"),
    **dict.fromkeys(("int", "int32", "int64", "integer"), "int"),
    **dict.fromkeys(("bool", "boolean"), "bool"),
    **dict.fromkeys(("string", "str", "text", "category"), "string"),
    "list[str]": "list_string",
    "list[float]": "list_float",
}
ARROW_TYPES: dict[str, pa.DataType] = {
    "float": pa.float64(),
    "int": pa.int64(),
    "bool": pa.bool_(),
    "string": pa.string(),
    "list_string": pa.list_(pa.string()),
    "list_float": pa.list_(pa.float64()),
}
LIST_ELEMENT_KINDS: dict[str, str] = {"list_string": "string", "list_float": "float"}


class PredictionFailed(BatchError):
    """The predictor failed on valid records or returned an invalid output (the job fails)."""


class ChunkInterrupted(BatchError):
    """A stop was requested (`stop()` returned true) between two sub-batches of a chunk: nothing of the
    chunk was written, it stays pending (J05: a cancelled workflow activity)."""


# ----------------------------------------------------------------------------- locations


def published_dir(paths: FactoryPaths, job_key: str) -> Path:
    """Where a completed job's output, failed rows and final manifest are published."""
    return paths.reports / "batch" / job_key


def rejected_dir(paths: FactoryPaths, job_key: str) -> Path:
    """Where a `tolerance_exceeded` job's failed-rows manifest is written (no output)."""
    return paths.reports / "batch-rejected" / job_key


def checkpoint_dir(paths: FactoryPaths, job_key: str) -> Path:
    return paths.checkpoints / "batch" / job_key


def _staging(base: Path, job_key: str) -> list[Path]:
    if not base.is_dir():
        return []
    return sorted(p for p in base.iterdir() if p.name.startswith(f"{STAGING_PREFIX}{job_key}-"))


def _rel(paths: FactoryPaths, p: Path) -> str:
    return p.relative_to(paths.root).as_posix()


def _now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


# ----------------------------------------------------------------------------- durable files


def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write_file(path: Path, data: bytes, *, crash_mid: str | None = None) -> None:
    """Write `data` to `path` and fsync it. With `crash_mid`, the crash point fires after half of
    the bytes were written and fsynced (a torn write)."""
    with path.open("wb") as fh:
        half = len(data) // 2 if crash_mid else len(data)
        fh.write(data[:half])
        fh.flush()
        os.fsync(fh.fileno())
        if crash_mid:
            crash_point(crash_mid)
            fh.write(data[half:])
            fh.flush()
            os.fsync(fh.fileno())


def _write_atomic(path: Path, data: bytes, *, crash_mid: str | None = None) -> None:
    tmp = path.with_name(path.name + ".tmp")
    _write_file(tmp, data, crash_mid=crash_mid)
    os.replace(tmp, path)
    _fsync_dir(path.parent)


def _remove(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path, ignore_errors=True)
    else:
        path.unlink(missing_ok=True)


def _quarantine(paths: FactoryPaths, src: Path, job_key: str) -> Path:
    dest = paths.quarantine / "batch" / f"{src.parent.name}-{job_key}-{uuid.uuid4().hex[:12]}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    os.replace(src, dest)
    _fsync_dir(src.parent)
    return dest


def _move_into_place(src: Path, dest: Path) -> None:
    os.rename(src, dest)  # dest does not exist (checked under the ledger write lock)
    _fsync_dir(dest.parent)


# ----------------------------------------------------------------------------- schemas and code


def _bundle_json(loaded: LoadedCandidate, rel: str) -> Any:
    try:
        return json.loads((loaded.bundle_dir / rel).read_text("utf-8"))
    except (OSError, ValueError):
        return None


def declared_input_fields(loaded: LoadedCandidate) -> frozenset[str]:
    """Field names of the verified bundle's input schema (the only field names failed rows show)."""
    doc = _bundle_json(loaded, "schema/input.json")
    fields = doc.get("fields") if isinstance(doc, Mapping) else None
    if not isinstance(fields, list):
        return frozenset()
    return frozenset(f["name"] for f in fields if isinstance(f, Mapping) and isinstance(f.get("name"), str))


@dataclass(frozen=True)
class OutputSpec:
    schema: pa.Schema  # row_id + the declared fields, in declared order
    kinds: dict[str, str]  # field -> "float" | "int" | "bool" | "string" | "list_string" | "list_float"


def output_spec(loaded: LoadedCandidate) -> OutputSpec:
    """The declared output fields of the bundle's `schema/output.json`. Raises PredictorLoadError
    when the file is missing or unreadable, declares no fields, repeats a field, uses `row_id`, or
    uses a dtype batch cannot store without conversion: output types are never inferred."""
    doc = _bundle_json(loaded, "schema/output.json")
    fields = doc.get("fields") if isinstance(doc, Mapping) else None
    if not isinstance(fields, list) or not fields:
        raise PredictorLoadError(
            "the bundle's schema/output.json is missing, unreadable or declares no fields; "
            "batch output types are never inferred"
        )
    arrow: list[pa.Field] = [pa.field(ROW_ID, pa.string(), nullable=False)]
    kinds: dict[str, str] = {}
    for f in fields:
        name = f.get("name") if isinstance(f, Mapping) else None
        if not isinstance(name, str) or not name or name == ROW_ID or name in kinds:
            raise PredictorLoadError(f"schema/output.json has an invalid or repeated field name {name!r}")
        dtype = str(f.get("dtype", "")).lower()
        if dtype not in OUTPUT_KINDS:
            raise PredictorLoadError(
                f"output field {name!r} has dtype {dtype!r}; batch stores only "
                f"{sorted(set(OUTPUT_KINDS.values()))} without conversion"
            )
        kinds[name] = OUTPUT_KINDS[dtype]
        arrow.append(pa.field(name, ARROW_TYPES[kinds[name]]))
    return OutputSpec(pa.schema(arrow), kinds)


def _module_file(module: str) -> Path | None:
    mod = sys.modules.get(module)
    origin = getattr(mod, "__file__", None)
    if origin is None:
        try:
            spec = importlib.util.find_spec(module)
        except (ImportError, ValueError):
            return None
        origin = spec.origin if spec is not None else None
    return Path(origin) if origin and Path(origin).is_file() else None


def code_digest(predictor: Predictor, case: str) -> str:
    """Digest of the code that scores and encodes rows: the output-deciding modules of this batch package
    (`OUTPUT_CODE_FILES`: job.py and run.py; the J05 plumbing modules are deliberately not part of it), every
    module of the package the case loader resolves to (`LOADERS[case]`, e.g. the anomaly
    predictor and its feature encoding), the module of the predictor's class, and the conversion
    tables (OUTPUT_KINDS, ARROW_TYPES, ERROR_CODES). File contents, not paths, are hashed."""
    files: dict[str, str] = {}

    def add_package(label: str, directory: Path) -> None:
        for f in sorted(directory.glob("*.py")):
            files[f"{label}/{f.name}"] = digest_file(f)

    # Only the batch modules that decide WHAT is written: `job.py` (input checks, the plan, row ids) and
    # `run.py` (the Predictor call, output types, error codes, chunk and manifest bytes). `steps.py`,
    # `workflow.py`, `limits.py` and `cli.py` (J05) only cut, order and limit the same calls: editing them
    # cannot change an output byte, so it must not name another job (tests/unit/test_j05_batch_workflow.py
    # shows which files count).
    for name in OUTPUT_CODE_FILES:
        files[f"mlops_factory.batch/{name}"] = digest_file(BATCH_DIR / name)
    target = LOADERS.get(case)
    if target:
        module = target.partition(":")[0]
        origin = _module_file(module)
        if origin is not None:
            add_package(module.rpartition(".")[0] or module, origin.parent)
    cls_module = type(predictor).__module__
    origin = _module_file(cls_module)
    if origin is not None:
        files[f"predictor:{cls_module}"] = digest_file(origin)
    return digest_json(
        {
            "files": files,
            "output_kinds": OUTPUT_KINDS,
            "arrow_types": {k: str(v) for k, v in ARROW_TYPES.items()},
            "error_codes": [list(p) for p in ERROR_CODES],
        }
    )


# ----------------------------------------------------------------------------- scoring


def error_code(text: object) -> str:
    low = text.lower() if isinstance(text, str) else ""
    return next((code for needle, code in ERROR_CODES if needle in low), "invalid_input")


def _refine_code(code: str, record: Mapping[str, Any], field: str) -> str:
    """A finiteness error on a value that is not a number at all is a type error; on no value, a
    missing value. (The predictor's message does not distinguish them; the record's type does.)"""
    if field == "*" or field not in record or code != "not_finite_number":
        return code
    value = record[field]
    if value is None:
        return "missing_value"
    if isinstance(value, bool) or not isinstance(value, int | float):
        return "wrong_type"
    return code


def _unwrap(value: Any) -> Any:
    item = getattr(value, "item", None)
    if callable(item) and getattr(value, "shape", None) == ():
        return item()
    return value


def _scalar_ok(value: Any, kind: str) -> bool:
    if kind == "bool":
        return isinstance(value, bool)
    if kind == "int":
        return isinstance(value, int) and not isinstance(value, bool) and INT64_MIN <= value <= INT64_MAX
    if kind == "float":
        return isinstance(value, float) and math.isfinite(value)
    return isinstance(value, str)


def _strict(value: Any, kind: str, field: str) -> Any:
    """The value unchanged if its type is exactly the declared kind (numpy scalars unwrapped, as
    the online app renders them; None is kept as null), else PredictionFailed. Nothing is
    converted: a bool is not a number, an int is not a float, a float is not an int.

    A list kind (U04) follows the same rules: the value is a Python `list` itself (a tuple, a
    string or any numpy array, also a 0-d one wrapping a list, is refused; arrays are not
    unwrapped at the list level), or None, kept as null exactly like a null scalar (never turned
    into `[]`). Every element is exactly the element kind after the scalar unwrapping
    (`list_float`: finite floats); an element None is refused. Only types are checked here: a
    case's own constraints on a list (distinct items, lengths, order) belong to its Predictor
    and to the trusted evaluator."""
    element = LIST_ELEMENT_KINDS.get(kind)
    if element is None:
        value = _unwrap(value)
        if value is None:
            return None
        ok = _scalar_ok(value, kind)
    elif value is None:
        return None
    elif isinstance(value, list):
        value = [_unwrap(v) for v in value]
        ok = all(v is not None and _scalar_ok(v, element) for v in value)
    else:
        ok = False
    if not ok:
        raise PredictionFailed(f"invalid_prediction:{field}")
    return value


def _check_outputs(outputs: object, n: int, kinds: Mapping[str, str]) -> list[dict[str, Any]]:
    """One output per record, each with exactly the declared fields (in every sub-batch) and
    values of exactly the declared types."""
    if not isinstance(outputs, Sequence) or isinstance(outputs, str | bytes) or len(outputs) != n:
        raise PredictionFailed("invalid_prediction:count")
    names = set(kinds)
    out: list[dict[str, Any]] = []
    for o in outputs:
        if not isinstance(o, Mapping) or set(o) != names:
            raise PredictionFailed("invalid_prediction:fields")
        out.append({k: _strict(o[k], kind, k) for k, kind in kinds.items()})
    return out


def score_records(
    predictor: Predictor,
    records: Sequence[Mapping[str, Any]],
    row_ids: Sequence[str],
    *,
    declared: frozenset[str],
    kinds: Mapping[str, str],
    stop: Callable[[], bool] | None = None,
) -> tuple[list[tuple[str, dict[str, Any]]], list[dict[str, Any]]]:
    """Scored (row id, output) pairs and failed rows, both in input order.

    `stop` (optional) is asked before every sub-batch; true raises `ChunkInterrupted` (nothing is kept).

    Records go to `predictor.predict` in sub-batches of `info.max_batch`. A sub-batch rejected
    with `InvalidInput` loses the indexed records, and the rest is predicted again (every round
    removes at least one record). An `InvalidInput` without a record index, any other exception
    and an invalid output fail the chunk (`PredictionFailed`)."""
    max_batch = max(1, int(predictor.info.max_batch))
    scored: list[tuple[int, dict[str, Any]]] = []
    failed: dict[int, set[tuple[str, str]]] = {}
    for start in range(0, len(records), max_batch):
        pending = list(range(start, min(start + max_batch, len(records))))
        while pending:
            if stop is not None and stop():
                raise ChunkInterrupted("stop requested")
            batch = [records[i] for i in pending]
            try:
                outputs = predictor.predict(batch)
            except InvalidInput as exc:
                bad: dict[int, set[tuple[str, str]]] = {}
                for e in exc.errors if isinstance(exc.errors, list) else []:
                    idx = e.get("index") if isinstance(e, Mapping) else None
                    if isinstance(idx, int) and not isinstance(idx, bool) and 0 <= idx < len(batch):
                        field = e.get("field")
                        name = field if isinstance(field, str) and field in declared else "*"
                        code = _refine_code(error_code(e.get("error")), batch[idx], name)
                        bad.setdefault(pending[idx], set()).add((name, code))
                if not bad:
                    raise PredictionFailed("invalid_input_without_record_index") from None
                for i, errs in bad.items():
                    failed.setdefault(i, set()).update(errs)
                pending = [i for i in pending if i not in bad]
                continue
            except Exception as exc:  # noqa: BLE001 - class name only: predictor text may quote values
                raise PredictionFailed(f"predictor_error:{type(exc).__name__}") from None
            for i, out in zip(pending, _check_outputs(outputs, len(batch), kinds), strict=True):
                scored.append((i, out))
            break
    scored.sort(key=lambda p: p[0])
    rows_failed = [
        {"row_id": row_ids[i], "errors": [{"field": f, "code": c} for f, c in sorted(failed[i])]}
        for i in sorted(failed)
    ]
    return [(row_ids[i], out) for i, out in scored], rows_failed


def chunk_table(scored: Sequence[tuple[str, Mapping[str, Any]]], schema: pa.Schema) -> pa.Table:
    """The chunk's rows with the declared types. The values were checked by `_strict`, so the
    conversion to Arrow changes nothing."""
    rows = [{ROW_ID: rid, **out} for rid, out in scored]
    try:
        return pa.Table.from_pylist(rows, schema=schema)
    except (pa.ArrowException, TypeError, ValueError, OverflowError) as exc:
        raise PredictionFailed("invalid_prediction:arrow") from exc


def parquet_bytes(table: pa.Table) -> bytes:
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink, compression="snappy")
    return bytes(sink.getvalue().to_pybytes())


# ----------------------------------------------------------------------------- request


def _check_request(request: BatchRequest) -> None:
    if request.case not in CASES:
        raise BatchRequestError(f"unknown case {request.case!r}")
    if not is_digest(request.candidate):
        raise BatchRequestError("candidate must be a digest sha256:<64 hex>; aliases are not resolved")
    if request.release_id is not None and not (
        isinstance(request.release_id, str) and IDENTIFIER.fullmatch(request.release_id)
    ):
        raise BatchRequestError("release_id must be an identifier [a-z0-9][a-z0-9_.:-]{0,127}")
    rows = request.chunk_rows
    if isinstance(rows, bool) or not isinstance(rows, int) or not 1 <= rows <= MAX_CHUNK_ROWS:
        raise BatchRequestError(f"chunk_rows must be an integer 1-{MAX_CHUNK_ROWS}")
    if not Path(request.input_path).is_file():
        raise BatchRequestError("the input file does not exist")


def check_release(paths: FactoryPaths, request: BatchRequest) -> None:
    """S05: a job attributed to a release must name a release recorded for its case *and* its
    candidate (`runtime.releases`), so batch output is never attributed to another candidate's
    release, nor to a release that was never deployed. Refused before anything starts."""
    if request.release_id is None:
        return
    from mlops_factory.runtime.releases import history

    try:
        recorded = [r for r in history(paths, request.case) if r.release_id == request.release_id]
    except Exception as exc:  # an unreadable ledger refuses the attribution
        raise BatchRequestError(f"the release records cannot be read ({type(exc).__name__})") from exc
    if not recorded:
        raise BatchRequestError(
            f"release {request.release_id} is not a recorded release of {request.case}; "
            "omit release_id to attribute the job to the candidate only"
        )
    others = sorted({r.candidate for r in recorded if r.candidate != request.candidate})
    if others:
        raise BatchRequestError(
            f"release {request.release_id} was recorded for candidate {others[0]}, not {request.candidate}"
        )


def deployment_policy(paths: FactoryPaths, case: str) -> tuple[str, float]:
    """(digest of the case's deployment contract, its batch_max_failed_row_rate)."""
    from mlops_factory.contracts.contracts import DeploymentContract
    from mlops_factory.contracts.registry import load_document

    p = paths.root / "contracts" / "cases" / case / "deployment.yaml"
    try:
        doc = load_document(p, expect=DeploymentContract)
    except Exception as exc:  # any unreadable or invalid contract refuses the job
        raise BatchRequestError(
            f"the deployment contract of {case} is not usable ({type(exc).__name__})"
        ) from exc
    if not isinstance(doc, DeploymentContract) or doc.case != case:
        raise BatchRequestError(f"contracts/cases/{case}/deployment.yaml is not a {case} deployment contract")
    return doc.content_digest(), float(doc.batch_max_failed_row_rate)


def exceeds(failed: int, rows: int, rate: float) -> bool:
    """failed / rows > rate, decided exactly (the rate as written, e.g. 0.1 == 1/10)."""
    return Fraction(failed, rows) > Fraction(repr(rate))


# ----------------------------------------------------------------------------- published documents


def read_manifest(path: Path) -> BatchManifest:
    try:
        return BatchManifest.model_validate_json(path.read_bytes())
    except (OSError, ValidationError) as exc:
        raise BatchIntegrityError(f"{path.name} is not a readable batch manifest") from exc


def _staged_manifest_ok(staging: Path, manifest_digest: str | None) -> bool:
    """A staging directory holds exactly the manifest the ledger recorded, and the files it names."""
    try:
        if manifest_digest is None or digest_file(staging / MANIFEST_NAME) != manifest_digest:
            return False
        man = read_manifest(staging / MANIFEST_NAME)
        return digest_file(staging / man.output_file) == man.output_digest and (
            digest_file(staging / man.failed_rows_file) == man.failed_rows_digest
        )
    except (OSError, BatchIntegrityError):
        return False


def _staged_failed_ok(staging: Path, failed_digest: str | None) -> bool:
    try:
        return failed_digest is not None and digest_file(staging / FAILED_NAME) == failed_digest
    except OSError:
        return False


def verify_published(paths: FactoryPaths, job: JobRecord) -> BatchManifest:
    """The authoritative check that a job completed and its published files are intact.

    The job is re-read from the ledger (the given record may be stale): it must be `completed`
    with the same manifest digest, and `reports/batch/<key>/` must hold that manifest and the
    output and failed-rows files with the manifest's digests; the manifest must agree with the
    ledger (key, state, candidate, input digest, rows, failed rows, output digest). A job that
    is not completed, or whose directory was quarantined, missing or changed, raises
    BatchIntegrityError."""
    current = load_job(paths.control_db, job.job_key)
    if current is None or current.state != "completed" or not current.manifest_digest:
        state = current.state if current is not None else "unknown"
        raise BatchIntegrityError(f"batch job {job.job_key} is {state}, not completed")
    if job.manifest_digest not in (None, current.manifest_digest):
        raise BatchIntegrityError(f"batch job {job.job_key} was recorded with another manifest")
    pub = published_dir(paths, job.job_key)
    path = pub / MANIFEST_NAME
    if current.manifest_path != _rel(paths, path):
        raise BatchIntegrityError(f"batch job {job.job_key} records an unexpected manifest path")
    if not path.is_file() or digest_file(path) != current.manifest_digest:
        raise BatchIntegrityError(f"the published manifest of {job.job_key} is missing or changed")
    man = read_manifest(path)
    agrees = (
        man.job_key == current.job_key
        and man.state == "completed"
        and man.candidate == current.candidate
        and man.input_digest == current.input_digest
        and man.rows == current.n_rows
        and man.failed_rows == current.failed_rows
        and man.output_digest == current.output_digest
    )
    if not agrees:
        raise BatchIntegrityError(f"the published manifest of {job.job_key} disagrees with the ledger")
    for name, want in ((man.output_file, man.output_digest), (man.failed_rows_file, man.failed_rows_digest)):
        f = pub / name
        if not f.is_file() or digest_file(f) != want:
            raise BatchIntegrityError(f"the published {name} of {job.job_key} is missing or changed")
    return man


# ----------------------------------------------------------------------------- settlement


def _place(
    paths: FactoryPaths,
    store: BatchStore,
    conn: Any,
    job: JobRecord,
    base: Path,
    dest: Path,
    ok: Callable[[Path], bool],
    kind: str,
) -> None:
    """Move the staging directory that matches the ledger into `dest` (it does not exist yet)."""
    for staging in _staging(base, job.job_key):
        if ok(staging):
            _move_into_place(staging, dest)
            store.record(conn, job, kind, {"dir": _rel(paths, dest)})
            return


def settle(paths: FactoryPaths, store: BatchStore, job_key: str) -> JobRecord | None:
    """Make the files of a job agree with its ledger state, under the ledger write lock.

    - completed: a missing `reports/batch/<key>/` is moved into place from the staging
      directory that matches the recorded manifest digest (a crash between the ledger commit and
      the move); tolerance_exceeded: the same for `reports/batch-rejected/<key>/`;
    - any other state: a published (or rejected) directory of the job is moved to
      `.factory/quarantine/batch/` (it cannot be complete: only a completed job is published);
    - final states: the job's remaining staging directories and checkpoints are removed.
    Idempotent; events are recorded only when something was moved or removed."""
    with store.locked() as conn:
        job = store.job_in(conn, job_key)
        if job is None:
            return None
        pub, rej = published_dir(paths, job_key), rejected_dir(paths, job_key)
        if job.state == "completed":
            if not pub.exists():
                _place(
                    paths,
                    store,
                    conn,
                    job,
                    pub.parent,
                    pub,
                    lambda d: _staged_manifest_ok(d, job.manifest_digest),
                    "published",
                )
        elif pub.exists():
            dest = _quarantine(paths, pub, job_key)
            store.record(conn, job, "published_quarantined", {"state": job.state, "to": _rel(paths, dest)})
        if job.state == "tolerance_exceeded":
            if not rej.exists():
                _place(
                    paths,
                    store,
                    conn,
                    job,
                    rej.parent,
                    rej,
                    lambda d: _staged_failed_ok(d, job.failed_manifest_digest),
                    "rejected_written",
                )
        elif rej.exists():
            dest = _quarantine(paths, rej, job_key)
            store.record(conn, job, "rejected_quarantined", {"state": job.state, "to": _rel(paths, dest)})
        if job.state in FINAL_STATES:
            leftovers = _staging(pub.parent, job_key) + _staging(rej.parent, job_key)
            for d in leftovers:
                _remove(d)
            if leftovers:
                store.record(conn, job, "staging_removed", {"count": len(leftovers)})
            ckpt = checkpoint_dir(paths, job_key)
            if ckpt.exists():
                shutil.rmtree(ckpt, ignore_errors=True)
                store.record(conn, job, "checkpoints_removed")
    return job


def _result(paths: FactoryPaths, job: JobRecord, *, resumed: bool) -> BatchResult:
    state: BatchState
    if job.state == "completed":
        state = "completed"
    elif job.state == "tolerance_exceeded":
        state = "tolerance_exceeded"
    elif job.state == "cancelled":
        state = "cancelled"
    else:
        state = "failed"
    manifest = paths.root / job.manifest_path if state == "completed" and job.manifest_path else None
    failed = paths.root / job.failed_manifest_path if job.failed_manifest_path else None
    return BatchResult(
        job_key=job.job_key,
        state=state,
        rows=job.n_rows,
        failed_rows=job.failed_rows or 0,
        output_manifest=manifest,
        failed_manifest=failed if state in ("completed", "tolerance_exceeded") else None,
        resumed=resumed,
    )


def settled_result(paths: FactoryPaths, store: BatchStore, job_key: str, *, resumed: bool) -> BatchResult:
    """`settle`, then the result; a completed job's files are verified (`verify_published`)."""
    job = settle(paths, store, job_key)
    if job is None:  # pragma: no cover - job rows are never deleted
        raise BatchIntegrityError(f"batch job {job_key} is not in the ledger")
    if job.state == "completed":
        verify_published(paths, job)
    return _result(paths, job, resumed=resumed)


# ----------------------------------------------------------------------------- runner


@dataclass
class _Runner:
    paths: FactoryPaths
    store: BatchStore
    plan: JobPlan
    inp: BatchInput
    loaded: LoadedCandidate
    spec: OutputSpec
    rate: float
    contract: str
    resumed: bool
    attempt: int
    stop: Callable[[], bool] | None = None

    def __post_init__(self) -> None:
        self.key = self.plan.job_key
        self.tag = uuid.uuid4().hex[:12]
        self.chunk_dir = checkpoint_dir(self.paths, self.key)
        self.declared = declared_input_fields(self.loaded)

    # ------------------------------------------------------------------ main

    def run(self) -> BatchResult:
        try:
            self._reconcile()
            job: JobRecord | None = None
            for chunk in self.store.chunks(self.key):
                if chunk.state == "committed":
                    continue
                if not self.store.begin_chunk(self.key, chunk.index):
                    job = self.store.finish(self.key, "cancelled", error="cancel_requested")
                    break
                self._process(chunk)
            if job is None:
                self._decide()
        except LostOwnership:
            raise  # someone else owns the job now: touch nothing
        except BatchError as exc:
            return self._fail(str(exc) if isinstance(exc, PredictionFailed) else type(exc).__name__)
        except Exception as exc:  # noqa: BLE001 - any failure ends the attempt as failed (resumable)
            log.error("batch job %s failed (%s)", self.key, type(exc).__name__)
            return self._fail(f"error:{type(exc).__name__}")
        except BaseException:  # interrupted (SIGINT): leave the job resumable, then re-raise
            self._fail_quietly("interrupted")
            raise
        return settled_result(self.paths, self.store, self.key, resumed=self.resumed)

    def _fail(self, code: str) -> BatchResult:
        self._fail_quietly(code)
        try:
            # also when the failure hid a committed end state (e.g. an error after the commit)
            return settled_result(self.paths, self.store, self.key, resumed=self.resumed)
        except BatchIntegrityError:
            raise
        except Exception:  # noqa: BLE001 - ledger unreachable: nothing was moved into place by this run
            return BatchResult(self.key, "failed", self.plan.n_rows, 0, None, None, resumed=self.resumed)

    def _fail_quietly(self, code: str) -> JobRecord | None:
        try:
            return self.store.finish(self.key, "failed", error=code[:200])
        except Exception:  # noqa: BLE001 - best effort; the lease then expires
            return None

    # ------------------------------------------------------------------ resume

    def _reconcile(self) -> None:
        self.chunk_dir.mkdir(parents=True, exist_ok=True)
        keep: set[str] = set()
        for c in self.store.chunks(self.key):
            if c.state == "written":
                self.store.discard_chunk(self.key, c.index, "uncommitted")
            elif c.state == "committed":
                p = self.chunk_dir / (c.output_file or "")
                if not c.output_file or not p.is_file():
                    self.store.discard_chunk(self.key, c.index, "missing")
                elif digest_file(p) != c.output_digest:
                    self.store.discard_chunk(self.key, c.index, "digest_mismatch")
                else:
                    keep.add(c.output_file)
        for p in self.chunk_dir.iterdir():  # torn writes, discarded chunks, files of a taken-over owner
            if p.name not in keep:
                _remove(p)
        # staging of earlier attempts was never decided by the ledger (the job is not final)
        stale = _staging(self.paths.reports / "batch", self.key)
        stale += _staging(self.paths.reports / "batch-rejected", self.key)
        for d in stale:
            _remove(d)
        if stale:
            self.store.note(self.key, "staging_removed", {"count": len(stale)})
        settle(self.paths, self.store, self.key)  # quarantines a published dir of this unfinished job

    # ------------------------------------------------------------------ chunks

    def _process(self, chunk: ChunkState) -> None:
        sl = self.inp.table.slice(chunk.first_row, chunk.n_rows)
        row_ids = [str(v) for v in sl.column(ROW_ID).to_pylist()]
        records = sl.drop_columns([ROW_ID]).to_pylist()
        scored, failed = score_records(
            self.loaded.predictor,
            records,
            row_ids,
            declared=self.declared,
            kinds=self.spec.kinds,
            stop=self.stop,
        )
        data = parquet_bytes(chunk_table(scored, self.spec.schema))
        digest = digest_bytes(data)
        name = f"chunk-{chunk.index:06d}.{self.tag}.parquet"
        path = self.chunk_dir / name
        _write_atomic(path, data, crash_mid=CRASH_MID_CHUNK)
        self.store.mark_written(
            self.key,
            chunk.index,
            output_file=name,
            output_digest=digest,
            scored_rows=len(scored),
            failed=failed,
        )
        crash_point(CRASH_BEFORE_COMMIT)
        if digest_file(path) != digest:
            raise BatchIntegrityError(f"chunk {chunk.index} changed on disk right after it was written")
        self.store.mark_committed(self.key, chunk.index)
        crash_point(CRASH_AFTER_COMMIT)

    def _chunk_tables(self, chunks: Sequence[ChunkState]) -> list[pa.Table]:
        tables = []
        for c in chunks:
            data = (self.chunk_dir / (c.output_file or "")).read_bytes()
            if c.state != "committed" or digest_bytes(data) != c.output_digest:
                raise BatchIntegrityError(f"chunk {c.index} does not match its committed digest")
            table = pq.read_table(pa.BufferReader(data))
            if not table.schema.equals(self.spec.schema, check_metadata=False):
                raise BatchIntegrityError(f"chunk {c.index} does not have the declared columns and types")
            tables.append(table)
        return tables

    # ------------------------------------------------------------------ end

    def _failed_doc(self, chunks: Sequence[ChunkState], state: str) -> bytes:
        entries = [f for c in chunks for f in c.failed]
        n = self.plan.n_rows
        doc = FailedRowsManifest.model_validate(
            {
                "schema_version": FAILED_SCHEMA,
                "job_key": self.key,
                "state": state,
                "case": self.plan.case,
                "candidate": self.plan.candidate,
                "release_id": self.plan.release_id,
                "input_digest": self.plan.input_digest,
                "rows": n,
                "failed_rows": len(entries),
                "failed_row_rate": len(entries) / n,
                "batch_max_failed_row_rate": self.rate,
                "deployment_contract": self.contract,
                "code_digest": self.plan.key["code_digest"],
                "entries": entries,
            }
        )
        return canonical_bytes(doc)

    def _new_staging(self, base: Path) -> Path:
        base.mkdir(parents=True, exist_ok=True)
        staging = base / f"{STAGING_PREFIX}{self.key}-{self.tag}"
        staging.mkdir()
        return staging

    def _decide(self) -> JobRecord:
        """Stage the job's documents, then let one ledger transaction decide the end state."""
        chunks = self.store.chunks(self.key)
        if any(c.state != "committed" for c in chunks):  # pragma: no cover - guarded by the loop
            raise BatchIntegrityError("not every chunk is committed")
        failed_rows = sum(c.failed_rows or 0 for c in chunks)
        if exceeds(failed_rows, self.plan.n_rows, self.rate):
            data = self._failed_doc(chunks, "tolerance_exceeded")
            staging = self._new_staging(self.paths.reports / "batch-rejected")
            _write_file(staging / FAILED_NAME, data)
            _fsync_dir(staging)
            crash_point(CRASH_BEFORE_PUBLISH)
            job = self.store.finish(
                self.key,
                "tolerance_exceeded",
                failed_rows=failed_rows,
                failed_manifest_path=_rel(self.paths, rejected_dir(self.paths, self.key) / FAILED_NAME),
                failed_manifest_digest=digest_bytes(data),
                error="batch_max_failed_row_rate_exceeded",
            )
            crash_point(CRASH_AFTER_PUBLISH)
            return job
        return self._publish(chunks, failed_rows)

    def _publish(self, chunks: Sequence[ChunkState], failed_rows: int) -> JobRecord:
        staging = self._new_staging(self.paths.reports / "batch")
        tables = self._chunk_tables(chunks)
        target = self.spec.schema
        out_path = staging / OUTPUT_NAME
        with pq.ParquetWriter(out_path, target, compression="snappy") as writer:
            for t in tables:
                writer.write_table(t)
        with out_path.open("rb+") as fh:
            os.fsync(fh.fileno())
        output_digest = digest_file(out_path)
        scored = sum(t.num_rows for t in tables)
        fdata = self._failed_doc(chunks, "completed")
        _write_file(staging / FAILED_NAME, fdata)
        info = self.loaded.predictor.info
        if info.model_version is None:  # pragma: no cover - the loader refuses such candidates
            raise BatchIntegrityError("the predictor has no numeric model version")
        n = self.plan.n_rows
        if scored + failed_rows != n:
            raise BatchIntegrityError(f"{scored} scored + {failed_rows} failed rows != {n} input rows")
        manifest = BatchManifest.model_validate(
            {
                "schema_version": MANIFEST_SCHEMA,
                "job_key": self.key,
                "state": "completed",
                "case": self.plan.case,
                "candidate": self.plan.candidate,
                "release_id": self.plan.release_id,
                "model_id": info.model_id,
                "model_version": info.model_version,
                "model": {
                    "name": info.model_id,
                    "version": info.model_version,
                    "artifact_digest": self.loaded.object_digest,
                },
                "bundle": self.loaded.object_digest,
                "preprocess_version": info.preprocess_version,
                "input_schema": info.input_schema,
                "output_schema": info.output_schema,
                "input_digest": self.plan.input_digest,
                "row_ids_digest": self.plan.row_ids_digest,
                "rows": n,
                "scored_rows": scored,
                "failed_rows": failed_rows,
                "failed_row_rate": failed_rows / n,
                "batch_max_failed_row_rate": self.rate,
                "deployment_contract": self.contract,
                "output_file": OUTPUT_NAME,
                "output_digest": output_digest,
                "output_columns": list(target.names),
                "failed_rows_file": FAILED_NAME,
                "failed_rows_digest": digest_bytes(fdata),
                "chunk_rows": self.plan.chunk_rows,
                "chunk_digests": [c.output_digest for c in chunks],
                "code_digest": self.plan.key["code_digest"],
                "attempts": self.attempt,
                "created_at": _now(),
            }
        )
        mdata = canonical_bytes(manifest)
        _write_file(staging / MANIFEST_NAME, mdata)
        _fsync_dir(staging)
        crash_point(CRASH_BEFORE_PUBLISH)
        pub = published_dir(self.paths, self.key)
        # the ledger decides (an accepted cancel wins here); `settle` then moves the staging into place
        job = self.store.finish(
            self.key,
            "completed",
            failed_rows=failed_rows,
            output_digest=output_digest,
            manifest_path=_rel(self.paths, pub / MANIFEST_NAME),
            manifest_digest=digest_bytes(mdata),
            failed_manifest_path=_rel(self.paths, pub / FAILED_NAME),
            failed_manifest_digest=digest_bytes(fdata),
        )
        crash_point(CRASH_AFTER_PUBLISH)
        return job


# ----------------------------------------------------------------------------- entry points


@dataclass(frozen=True)
class PreparedJob:
    """Everything a runner needs, before the ledger is touched: the checked input, the verified Predictor,
    the output spec, the deployment policy and the job plan (key and chunk plan)."""

    plan: JobPlan
    inp: BatchInput
    loaded: LoadedCandidate
    spec: OutputSpec
    rate: float
    contract: str


def prepare_request(paths: FactoryPaths, request: BatchRequest) -> PreparedJob:
    """Check the request and its input, verify the candidate and build the job plan (no ledger access).
    The one front half of `run_batch` and of the workflow's prepare step (J05): the same checks in the
    same order, so both name the same job."""
    _check_request(request)
    check_release(paths, request)
    inp = read_input(Path(request.input_path))
    loaded = load_predictor(paths, request.candidate)  # verified bundle; PredictorLoadError otherwise
    info = loaded.predictor.info
    if info.case != request.case:
        raise BatchRequestError(f"candidate {request.candidate} is for case {info.case}, not {request.case}")
    spec = output_spec(loaded)  # PredictorLoadError: no declared output types
    contract, rate = deployment_policy(paths, request.case)
    plan = plan_job(
        inp=inp,
        info=info,
        bundle=loaded.object_digest,
        release_id=request.release_id,
        chunk_rows=request.chunk_rows,
        deployment_contract=contract,
        max_failed_row_rate=rate,
        code_digest=code_digest(loaded.predictor, request.case),
    )
    return PreparedJob(plan=plan, inp=inp, loaded=loaded, spec=spec, rate=rate, contract=contract)


def run_batch(paths: FactoryPaths, request: BatchRequest) -> BatchResult:
    """Run, resume or return the batch job named by `request` (see the module docstring)."""
    prepared = prepare_request(paths, request)
    plan = prepared.plan
    store = BatchStore.open(paths.control_db)
    try:
        claim = store.claim(plan)
        if not claim.owned:  # final (also: an accepted cancel ended it at the claim)
            return settled_result(paths, store, plan.job_key, resumed=False)
        runner = _Runner(
            paths=paths,
            store=store,
            plan=plan,
            inp=prepared.inp,
            loaded=prepared.loaded,
            spec=prepared.spec,
            rate=prepared.rate,
            contract=prepared.contract,
            resumed=claim.resumed,
            attempt=claim.job.attempt,
        )
        return runner.run()
    finally:
        store.close()


def cancel_batch(paths: FactoryPaths, job_key: str) -> str | None:
    """Cancel a job; returns `BatchStore.request_cancel`'s answer: None (no such job),
    "cancelled", "cancel_requested" (a live owner ends it cancelled, nothing is published) or
    "completed" / "tolerance_exceeded" (too late: unchanged). The job's files are settled."""
    if not JOB_KEY.fullmatch(job_key):
        raise BatchRequestError("not a batch job key (bj-<64 hex>)")
    with BatchStore.open(paths.control_db) as store:
        state = store.request_cancel(job_key)
        if state is not None:
            settle(paths, store, job_key)
    return state


def describe_job(paths: FactoryPaths, job_key: str) -> dict[str, Any] | None:
    """The job, its chunk states and its history (counts and digests; no row ids, no values).
    The job's files are settled first (see `settle`)."""
    if not JOB_KEY.fullmatch(job_key):
        raise BatchRequestError("not a batch job key (bj-<64 hex>)")
    with BatchStore.open(paths.control_db) as store:
        job = settle(paths, store, job_key)
        if job is None:
            return None
        chunks = store.chunks(job_key)
        events = store.events(job_key)
    return {
        "job_key": job.job_key,
        "state": job.state,
        "case": job.case,
        "candidate": job.candidate,
        "release_id": job.release_id,
        "input_digest": job.input_digest,
        "code_digest": job.key.get("code_digest"),
        "rows": job.n_rows,
        "chunk_rows": job.chunk_rows,
        "attempt": job.attempt,
        "cancel_requested": job.cancel_requested,
        "failed_rows": job.failed_rows,
        "last_error": job.last_error,
        "output_manifest": job.manifest_path,
        "failed_manifest": job.failed_manifest_path,
        "published": published_dir(paths, job_key).is_dir(),
        "chunks": [
            {
                "index": c.index,
                "state": c.state,
                "rows": c.n_rows,
                "attempts": c.attempts,
                "digest": c.output_digest,
                "failed_rows": c.failed_rows,
            }
            for c in chunks
        ],
        "events": [{k: e[k] for k in ("seq", "attempt", "kind", "chunk_index", "at")} for e in events],
    }
