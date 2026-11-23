"""OpenLineage Job/Run/Dataset events with factory facets, kept as local JSON lines (R02).

Events are built with the installed `openlineage-python` client models (`event_v2`,
`facet_v2`) and serialized with its `Serde`; no client or transport is created, so nothing is
sent anywhere. Each event is validated before it is appended to
`.factory/lineage/openlineage.jsonl`.

Validation is offline. The package ships Python models but no JSON Schema file, so
`OL_SPEC_SUBSET` is a hand transcription of the required structure of the OpenLineage 2-0-2
RunEvent (BaseEvent, Run, Job, InputDataset, OutputDataset, BaseFacet) checked with
`jsonschema`, plus explicit checks of the formats jsonschema cannot check without extra
packages (RFC 3339 eventTime with a timezone, UUID runId, absolute producer/schema URIs).
Standard facets used here and every factory facet have their own schema; factory facets live
under the reserved `.invalid` domain (RFC 2606), which can never resolve, and their schemas
are shipped in this module (`FACET_SCHEMAS`).

Identity: run ids are deterministic UUIDv7 values (`generate_static_uuid`) from the recorded
time and the object they describe, so re-emitting the same run yields the same id; the file
keeps the first event per (runId, eventType) and later duplicates are skipped.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import attr
import jsonschema
from filelock import FileLock
from openlineage.client.event_v2 import InputDataset, Job, OutputDataset, Run, RunEvent, RunState
from openlineage.client.facet_v2 import (
    DatasetFacet,
    RunFacet,
    dataset_version_dataset,
    job_type_job,
)
from openlineage.client.serde import Serde
from openlineage.client.uuid import generate_static_uuid

from mlops_factory.canonical import digest_json, format_utc
from mlops_factory.contracts.manifests import (
    CandidateManifest,
    CandidateManifestV2,
    DataManifest,
    EvaluationReport,
    ReleaseManifest,
    RunRecord,
    TrialSpec,
)
from mlops_factory.lineage.docs import DocStore, LineageError, ManifestIndex, kind_of
from mlops_factory.paths import FactoryPaths

PRODUCER = "https://mlops-factory.invalid/producer/mlops_factory.lineage/1.0.0"
FACET_BASE = "https://mlops-factory.invalid/spec/facets/1-0-0/"
RUN_EVENT_SCHEMA = "https://openlineage.io/spec/2-0-2/OpenLineage.json#/$defs/RunEvent"
JOB_NAMESPACE = "mlops-factory"
DATASET_NAMESPACE = "factory://local"
EVENTS_FILE = "openlineage.jsonl"
DIGEST_RE = r"^sha256:[0-9a-f]{64}$"


def _schema_url(name: str) -> str:
    return f"{FACET_BASE}{name}.json#/$defs/{name}"


# ----------------------------------------------------------------------------- factory facets


@attr.define
class FactoryRunRunFacet(RunFacet):
    """The factory job/trial/run behind an OpenLineage run (MLflow holds only the run id)."""

    jobId: str
    trialKey: str
    attempt: int
    state: str
    device: str
    seed: int
    trialSpec: str
    runRecord: str
    mlflowRunId: str | None = attr.field(default=None)

    @staticmethod
    def _get_schema() -> str:
        return _schema_url("FactoryRunRunFacet")


@attr.define
class FactoryContractsRunFacet(RunFacet):
    """Digests of the contracts that governed the run."""

    business: str | None = attr.field(default=None)
    data: str | None = attr.field(default=None)
    experiment: str | None = attr.field(default=None)
    evaluation: str | None = attr.field(default=None)
    deployment: str | None = attr.field(default=None)

    @staticmethod
    def _get_schema() -> str:
        return _schema_url("FactoryContractsRunFacet")


@attr.define
class FactoryCandidateRunFacet(RunFacet):
    candidate: str  # digest of the CandidateManifest
    bundleObject: str
    case: str
    modelId: str
    modelName: str | None = attr.field(default=None)
    modelVersion: int | None = attr.field(default=None)

    @staticmethod
    def _get_schema() -> str:
        return _schema_url("FactoryCandidateRunFacet")


@attr.define
class FactoryEvaluationRunFacet(RunFacet):
    evaluationReport: str
    candidate: str
    evaluationContract: str
    evaluator: str
    verdict: str
    baselineCandidate: str | None = attr.field(default=None)

    @staticmethod
    def _get_schema() -> str:
        return _schema_url("FactoryEvaluationRunFacet")


@attr.define
class FactoryReleaseRunFacet(RunFacet):
    releaseId: str
    releaseManifest: str
    candidate: str
    permit: str
    slot: str
    routeGeneration: int
    recoveryRelease: str | None = attr.field(default=None)

    @staticmethod
    def _get_schema() -> str:
        return _schema_url("FactoryReleaseRunFacet")


@attr.define
class FactoryManifestDatasetFacet(DatasetFacet):
    """A factory document behind a dataset (data manifest, candidate, report, release)."""

    digest: str
    documentKind: str
    assetId: str | None = attr.field(default=None)
    kind: str | None = attr.field(default=None)
    license: str | None = attr.field(default=None)
    parents: list[str] | None = attr.field(default=None)

    @staticmethod
    def _get_schema() -> str:
        return _schema_url("FactoryManifestDatasetFacet")


@attr.define
class FactoryDocumentsDatasetFacet(DatasetFacet):
    """A set of factory documents (e.g. feedback events) used as one input."""

    documentKind: str
    digests: list[str]

    @staticmethod
    def _get_schema() -> str:
        return _schema_url("FactoryDocumentsDatasetFacet")


_D = {"type": "string", "pattern": DIGEST_RE}
_STR = {"type": "string", "minLength": 1}


def _facet_schema(name: str, props: Mapping[str, Any], required: Sequence[str]) -> dict[str, Any]:
    url = _schema_url(name)
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": url.split("#")[0],
        "$defs": {
            name: {
                "type": "object",
                "properties": {
                    "_producer": {"type": "string"},
                    "_schemaURL": {"const": url},
                    "_deleted": {"type": "boolean"},
                    **props,
                },
                "required": ["_producer", "_schemaURL", *required],
                "additionalProperties": False,
            }
        },
    }


FACET_SCHEMAS: dict[str, dict[str, Any]] = {
    s["$id"]: s
    for s in (
        _facet_schema(
            "FactoryRunRunFacet",
            {
                "jobId": _STR,
                "trialKey": _STR,
                "attempt": {"type": "integer", "minimum": 1},
                "state": {"enum": ["succeeded", "failed", "cancelled", "lost"]},
                "device": {"enum": ["cpu", "mps"]},
                "seed": {"type": "integer", "minimum": 0},
                "trialSpec": _D,
                "runRecord": _D,
                "mlflowRunId": _STR,
            },
            ["jobId", "trialKey", "attempt", "state", "device", "seed", "trialSpec", "runRecord"],
        ),
        _facet_schema(
            "FactoryContractsRunFacet",
            {k: _D for k in ("business", "data", "experiment", "evaluation", "deployment")},
            [],
        ),
        _facet_schema(
            "FactoryCandidateRunFacet",
            {
                "candidate": _D,
                "bundleObject": _D,
                "case": _STR,
                "modelId": _STR,
                "modelName": _STR,
                "modelVersion": {"type": "integer", "minimum": 1},
            },
            ["candidate", "bundleObject", "case", "modelId"],
        ),
        _facet_schema(
            "FactoryEvaluationRunFacet",
            {
                "evaluationReport": _D,
                "candidate": _D,
                "evaluationContract": _D,
                "evaluator": _D,
                "verdict": {"enum": ["pass", "fail", "inconclusive"]},
                "baselineCandidate": _D,
            },
            ["evaluationReport", "candidate", "evaluationContract", "evaluator", "verdict"],
        ),
        _facet_schema(
            "FactoryReleaseRunFacet",
            {
                "releaseId": _STR,
                "releaseManifest": _D,
                "candidate": _D,
                "permit": _D,
                "slot": {"enum": ["blue", "green"]},
                "routeGeneration": {"type": "integer", "minimum": 0},
                "recoveryRelease": _STR,
            },
            ["releaseId", "releaseManifest", "candidate", "permit", "slot", "routeGeneration"],
        ),
        _facet_schema(
            "FactoryManifestDatasetFacet",
            {
                "digest": _D,
                "documentKind": _STR,
                "assetId": _STR,
                "kind": _STR,
                "license": _STR,
                "parents": {"type": "array", "items": _D},
            },
            ["digest", "documentKind"],
        ),
        _facet_schema(
            "FactoryDocumentsDatasetFacet",
            {"documentKind": _STR, "digests": {"type": "array", "items": _D, "minItems": 1}},
            ["documentKind", "digests"],
        ),
    )
}

# Standard facets used here: the required part of their published schemas (transcribed).
_STD_FACETS: dict[str, dict[str, Any]] = {
    "https://openlineage.io/spec/facets/1-0-1/DatasetVersionDatasetFacet.json": {
        "type": "object",
        "properties": {"datasetVersion": {"type": "string"}},
        "required": ["_producer", "_schemaURL", "datasetVersion"],
    },
    "https://openlineage.io/spec/facets/2-0-4/JobTypeJobFacet.json": {
        "type": "object",
        "properties": {
            "processingType": {"enum": ["BATCH", "STREAMING", "SERVICE"]},
            "integration": {"type": "string"},
            "jobType": {"type": "string"},
        },
        "required": ["_producer", "_schemaURL", "processingType", "integration"],
    },
}

_FACETS_MAP = {"type": "object", "additionalProperties": {"$ref": "#/$defs/BaseFacet"}}
OL_SPEC_SUBSET: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "https://openlineage.io/spec/2-0-2/OpenLineage.json",
    "$ref": "#/$defs/RunEvent",
    "$defs": {
        "BaseFacet": {
            "type": "object",
            "properties": {"_producer": {"type": "string"}, "_schemaURL": {"type": "string"}},
            "required": ["_producer", "_schemaURL"],
            "additionalProperties": True,
        },
        "Run": {
            "type": "object",
            "properties": {"runId": {"type": "string"}, "facets": _FACETS_MAP},
            "required": ["runId"],
        },
        "Job": {
            "type": "object",
            "properties": {
                "namespace": {"type": "string", "minLength": 1},
                "name": {"type": "string", "minLength": 1},
                "facets": _FACETS_MAP,
            },
            "required": ["namespace", "name"],
        },
        "Dataset": {
            "type": "object",
            "properties": {
                "namespace": {"type": "string", "minLength": 1},
                "name": {"type": "string", "minLength": 1},
                "facets": _FACETS_MAP,
            },
            "required": ["namespace", "name"],
        },
        "InputDataset": {
            "allOf": [{"$ref": "#/$defs/Dataset"}, {"properties": {"inputFacets": _FACETS_MAP}}],
        },
        "OutputDataset": {
            "allOf": [{"$ref": "#/$defs/Dataset"}, {"properties": {"outputFacets": _FACETS_MAP}}],
        },
        "RunEvent": {
            "type": "object",
            "properties": {
                "eventTime": {"type": "string"},
                "producer": {"type": "string"},
                "schemaURL": {"type": "string"},
                "eventType": {"enum": ["START", "RUNNING", "COMPLETE", "ABORT", "FAIL", "OTHER"]},
                "run": {"$ref": "#/$defs/Run"},
                "job": {"$ref": "#/$defs/Job"},
                "inputs": {"type": "array", "items": {"$ref": "#/$defs/InputDataset"}},
                "outputs": {"type": "array", "items": {"$ref": "#/$defs/OutputDataset"}},
            },
            "required": ["eventTime", "producer", "schemaURL", "run", "job"],
        },
    },
}
_VALIDATOR = jsonschema.Draft202012Validator(OL_SPEC_SUBSET)


# ----------------------------------------------------------------------------- validation


def _is_abs_uri(value: object) -> bool:
    if not isinstance(value, str):
        return False
    parts = urlsplit(value)
    return bool(parts.scheme) and bool(parts.netloc or parts.path)


def _facet_problems(where: str, facets: object) -> list[str]:
    if not isinstance(facets, Mapping):
        return []
    problems: list[str] = []
    for key, facet in facets.items():
        at = f"{where}.{key}"
        if not isinstance(facet, Mapping):
            problems.append(f"{at}: facet is not an object")
            continue
        url = facet.get("_schemaURL")
        if not _is_abs_uri(facet.get("_producer")):
            problems.append(f"{at}: _producer must be an absolute URI")
        if not _is_abs_uri(url):
            problems.append(f"{at}: _schemaURL must be an absolute URI")
            continue
        assert isinstance(url, str)
        base, _, fragment = url.partition("#")
        if key.startswith("factory_"):
            schema = FACET_SCHEMAS.get(base)
            if schema is None:
                problems.append(f"{at}: no shipped schema for {url}")
                continue
            name = fragment.rsplit("/", 1)[-1]
            sub = {"$ref": f"#/$defs/{name}", "$defs": schema["$defs"]}
            if name not in schema["$defs"]:
                problems.append(f"{at}: schema URL fragment {fragment!r} names no definition")
                continue
            for err in jsonschema.Draft202012Validator(sub).iter_errors(dict(facet)):
                problems.append(f"{at}: {err.message}")
        elif base in _STD_FACETS:
            for err in jsonschema.Draft202012Validator(_STD_FACETS[base]).iter_errors(dict(facet)):
                problems.append(f"{at}: {err.message}")
        else:
            problems.append(f"{at}: facet schema {base} is not known offline (factory profile)")
    return problems


def validate_event(event: Mapping[str, Any]) -> list[str]:
    """Problems of one serialized RunEvent (empty list = valid). Checks are offline."""
    problems = [
        f"spec: {e.message} at {'/'.join(map(str, e.absolute_path))}" for e in _VALIDATOR.iter_errors(event)
    ]
    t = event.get("eventTime")
    if isinstance(t, str):
        try:
            parsed = datetime.fromisoformat(t)
            if parsed.tzinfo is None:
                problems.append("eventTime has no timezone")
        except ValueError:
            problems.append(f"eventTime {t!r} is not RFC 3339")
    for key in ("producer", "schemaURL"):
        if key in event and not _is_abs_uri(event.get(key)):
            problems.append(f"{key} must be an absolute URI")
    if event.get("schemaURL") not in (None, RUN_EVENT_SCHEMA):
        problems.append(f"schemaURL {event.get('schemaURL')!r} is not the 2-0-2 RunEvent schema")
    if "eventType" not in event:
        problems.append("factory profile: eventType is required")
    run = event.get("run")
    if isinstance(run, Mapping):
        try:
            uuid.UUID(str(run.get("runId")))
        except ValueError:
            problems.append(f"run.runId {run.get('runId')!r} is not a UUID")
        problems += _facet_problems("run.facets", run.get("facets"))
    job = event.get("job")
    if isinstance(job, Mapping):
        problems += _facet_problems("job.facets", job.get("facets"))
    for side, extra in (("inputs", "inputFacets"), ("outputs", "outputFacets")):
        for i, ds in enumerate(event.get(side) or []):
            if isinstance(ds, Mapping):
                problems += _facet_problems(f"{side}[{i}].facets", ds.get("facets"))
                problems += _facet_problems(f"{side}[{i}].{extra}", ds.get(extra))
    return problems


def to_dict(event: RunEvent) -> dict[str, Any]:
    out: dict[str, Any] = Serde.to_dict(event)
    return out


# ----------------------------------------------------------------------------- file


def events_path(lineage_dir: Path) -> Path:
    return lineage_dir / EVENTS_FILE


def read_events(lineage_dir: Path) -> list[dict[str, Any]]:
    p = events_path(lineage_dir)
    if not p.exists():
        return []
    out = []
    for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise LineageError(f"{EVENTS_FILE}:{n}: not JSON") from exc
    return out


def append_events(lineage_dir: Path, events: Iterable[RunEvent | Mapping[str, Any]]) -> int:
    """Validate and append events. Returns how many were new (first per runId+eventType wins)."""
    items = [to_dict(e) if isinstance(e, RunEvent) else dict(e) for e in events]
    for e in items:
        problems = validate_event(e)
        if problems:
            raise LineageError("invalid OpenLineage event: " + "; ".join(problems))
    lineage_dir.mkdir(parents=True, exist_ok=True)
    path = events_path(lineage_dir)
    with FileLock(str(path) + ".lock", timeout=30):
        seen = {(e["run"]["runId"], e.get("eventType")) for e in read_events(lineage_dir)}
        new = []
        for e in items:
            key = (e["run"]["runId"], e.get("eventType"))
            if key not in seen:
                seen.add(key)
                new.append(json.dumps(e, sort_keys=True, separators=(",", ":"), ensure_ascii=False))
        if new:
            with path.open("a", encoding="utf-8") as fh:
                fh.write("\n".join(new) + "\n")
                fh.flush()
    return len(new)


# ----------------------------------------------------------------------------- builders


def _run_id(instant: datetime, key: str) -> str:
    return str(generate_static_uuid(instant.astimezone(UTC), key.encode("utf-8")))


def manifest_facet(man: DataManifest) -> FactoryManifestDatasetFacet:
    return FactoryManifestDatasetFacet(
        digest=man.content_digest(),
        documentKind=kind_of(man),
        assetId=man.asset_id,
        kind=man.kind,
        license=man.source.license,
        parents=list(man.parents) or None,
        producer=PRODUCER,
    )


def _dataset_facets(version: str, factory: DatasetFacet) -> dict[str, DatasetFacet]:
    return {
        "version": dataset_version_dataset.DatasetVersionDatasetFacet(
            datasetVersion=version, producer=PRODUCER
        ),
        "factory_manifest"
        if isinstance(factory, FactoryManifestDatasetFacet)
        else "factory_documents": factory,
    }


def manifest_dataset_name(man: DataManifest) -> str:
    return f"data/{man.asset_id}"


def manifest_input(man: DataManifest) -> InputDataset:
    return InputDataset(
        DATASET_NAMESPACE,
        manifest_dataset_name(man),
        facets=_dataset_facets(man.content_digest(), manifest_facet(man)),
    )


def manifest_output(man: DataManifest) -> OutputDataset:
    return OutputDataset(
        DATASET_NAMESPACE,
        manifest_dataset_name(man),
        facets=_dataset_facets(man.content_digest(), manifest_facet(man)),
    )


def documents_input(name: str, document_kind: str, digests: Sequence[str]) -> InputDataset:
    facet = FactoryDocumentsDatasetFacet(
        documentKind=document_kind, digests=sorted(digests), producer=PRODUCER
    )
    return InputDataset(DATASET_NAMESPACE, name, facets=_dataset_facets(digest_json(sorted(digests)), facet))


def run_outputs_name(run: RunRecord) -> str:
    return f"runs/{run.job_id}/outputs"


def _run_outputs_version(run: RunRecord) -> str:
    return digest_json([f.model_dump(mode="python") for f in run.outputs])


def _doc_dataset(cls: type[InputDataset] | type[OutputDataset], name: str, digest: str, kind: str) -> Any:
    facet = FactoryManifestDatasetFacet(digest=digest, documentKind=kind, producer=PRODUCER)
    return cls(DATASET_NAMESPACE, name, facets=_dataset_facets(digest, facet))


def candidate_dataset_name(man: CandidateManifest | CandidateManifestV2) -> str:
    return f"candidates/{man.case}/{man.model_id}"


def _job(name: str, job_type: str) -> Job:
    return Job(
        namespace=JOB_NAMESPACE,
        name=name,
        facets={
            "jobType": job_type_job.JobTypeJobFacet(
                processingType="BATCH", integration="MLOPS_FACTORY", jobType=job_type, producer=PRODUCER
            )
        },
    )


def run_events(
    *,
    job_name: str,
    job_type: str,
    run_id: str,
    started_at: datetime,
    ended_at: datetime,
    succeeded: bool,
    inputs: Sequence[InputDataset],
    outputs: Sequence[OutputDataset],
    run_facets: Mapping[str, RunFacet],
) -> list[RunEvent]:
    """A START event and its COMPLETE/FAIL event for one run of a factory job."""
    job = _job(job_name, job_type)
    start = RunEvent(
        eventType=RunState.START,
        eventTime=format_utc(started_at),
        run=Run(runId=run_id, facets=dict(run_facets)),
        job=job,
        inputs=list(inputs),
        outputs=[],
        producer=PRODUCER,
    )
    end = RunEvent(
        eventType=RunState.COMPLETE if succeeded else RunState.FAIL,
        eventTime=format_utc(ended_at),
        run=Run(runId=run_id, facets=dict(run_facets)),
        job=job,
        inputs=list(inputs),
        outputs=list(outputs),
        producer=PRODUCER,
    )
    return [start, end]


def contracts_facet(digests: Mapping[Any, str]) -> FactoryContractsRunFacet:
    return FactoryContractsRunFacet(
        business=digests.get("business"),
        data=digests.get("data"),
        experiment=digests.get("experiment"),
        evaluation=digests.get("evaluation"),
        deployment=digests.get("deployment"),
        producer=PRODUCER,
    )


def run_facet(trial: TrialSpec, run: RunRecord) -> FactoryRunRunFacet:
    return FactoryRunRunFacet(
        jobId=run.job_id,
        trialKey=run.trial_key,
        attempt=run.attempt,
        state=run.state,
        device=run.device,
        seed=trial.seed,
        trialSpec=trial.content_digest(),
        runRecord=run.content_digest(),
        mlflowRunId=run.mlflow_run_id,
        producer=PRODUCER,
    )


def derivation_events(
    man: DataManifest, index: ManifestIndex, store: DocStore | None = None
) -> list[RunEvent]:
    """Events for the job that derived a data manifest from its parents (recorded created_at)."""
    data_parents = [index.get(d) for d in man.parents]
    inputs: list[InputDataset] = [manifest_input(p) for p in data_parents if p is not None]
    others = [d for d, p in zip(man.parents, data_parents, strict=True) if p is None]
    if others:
        kinds = set()
        for d in others:
            doc = store.find(d) if store is not None else None
            kinds.add(kind_of(doc) if doc is not None else "unresolved")
        kind = kinds.pop() if len(kinds) == 1 else "mixed"
        inputs.append(documents_input(f"documents/{man.asset_id}/parents", kind, others))
    transform = man.transforms[0].name if man.transforms else man.kind
    return run_events(
        job_name=f"{man.case or 'shared'}.{transform}.{man.asset_id}",
        job_type="DERIVE",
        run_id=_run_id(man.created_at, f"derive:{man.content_digest()}"),
        started_at=man.created_at,
        ended_at=man.created_at,
        succeeded=True,
        inputs=inputs,
        outputs=[manifest_output(man)],
        run_facets={},
    )


def training_events(trial: TrialSpec, run: RunRecord, split: DataManifest) -> list[RunEvent]:
    """The training run as recorded by its RunRecord (times are the recorded ones)."""
    out = _doc_dataset(OutputDataset, run_outputs_name(run), _run_outputs_version(run), "run-outputs")
    return run_events(
        job_name=f"{trial.case}.train.{trial.model_id}",
        job_type="TRAIN",
        run_id=_run_id(run.started_at, f"train:{run.job_id}:{run.attempt}"),
        started_at=run.started_at,
        ended_at=run.ended_at,
        succeeded=run.state == "succeeded",
        inputs=[manifest_input(split)],
        outputs=[out],
        run_facets={
            "factory_run": run_facet(trial, run),
            "factory_contracts": contracts_facet(trial.inputs.contract_digests),
        },
    )


def freeze_events(
    man: CandidateManifest | CandidateManifestV2,
    *,
    trial: TrialSpec,
    run: RunRecord,
    split: DataManifest,
    started_at: datetime,
    ended_at: datetime,
) -> list[RunEvent]:
    from mlops_factory.lineage.freeze import bundle_object_digest

    digest = man.content_digest()
    candidate = FactoryCandidateRunFacet(
        candidate=digest,
        bundleObject=bundle_object_digest(man),
        case=man.case,
        modelId=man.model_id,
        modelName=man.run.mlflow_model_name,
        modelVersion=man.run.mlflow_model_version,
        producer=PRODUCER,
    )
    return run_events(
        job_name=f"{man.case}.freeze.{man.model_id}",
        job_type="FREEZE",
        run_id=_run_id(man.created_at, f"freeze:{digest}"),
        started_at=started_at,
        ended_at=ended_at,
        succeeded=True,
        inputs=[
            manifest_input(split),
            _doc_dataset(InputDataset, run_outputs_name(run), _run_outputs_version(run), "run-outputs"),
        ],
        outputs=[_doc_dataset(OutputDataset, candidate_dataset_name(man), digest, kind_of(man))],
        run_facets={
            "factory_run": run_facet(trial, run),
            "factory_contracts": contracts_facet(man.contracts),
            "factory_candidate": candidate,
        },
    )


def evaluation_events(
    report: EvaluationReport, candidate: CandidateManifest, *, started_at: datetime, ended_at: datetime
) -> list[RunEvent]:
    digest = report.content_digest()
    facet = FactoryEvaluationRunFacet(
        evaluationReport=digest,
        candidate=report.candidate,
        evaluationContract=report.evaluation_contract,
        evaluator=report.evaluator,
        verdict=report.verdict,
        baselineCandidate=report.baseline_candidate,
        producer=PRODUCER,
    )
    return run_events(
        job_name=f"{candidate.case}.evaluate.{candidate.model_id}",
        job_type="EVALUATE",
        run_id=_run_id(report.created_at, f"evaluate:{digest}"),
        started_at=started_at,
        ended_at=ended_at,
        succeeded=True,
        inputs=[
            _doc_dataset(
                InputDataset, candidate_dataset_name(candidate), report.candidate, kind_of(candidate)
            ),
            _doc_dataset(InputDataset, f"predictions/{digest}", report.predictions, "predictions"),
        ],
        outputs=[
            _doc_dataset(
                OutputDataset, f"evaluations/{candidate.case}/{candidate.model_id}", digest, kind_of(report)
            )
        ],
        run_facets={
            "factory_evaluation": facet,
            "factory_contracts": contracts_facet({"evaluation": report.evaluation_contract}),
        },
    )


def release_events(release: ReleaseManifest, candidate: CandidateManifest) -> list[RunEvent]:
    digest = release.content_digest()
    facet = FactoryReleaseRunFacet(
        releaseId=release.release_id,
        releaseManifest=digest,
        candidate=release.candidate,
        permit=release.permit,
        slot=release.slot,
        routeGeneration=release.route_generation,
        recoveryRelease=release.recovery_release,
        producer=PRODUCER,
    )
    return run_events(
        job_name=f"{release.case}.release",
        job_type="RELEASE",
        run_id=_run_id(release.created_at, f"release:{digest}"),
        started_at=release.created_at,
        ended_at=release.created_at,
        succeeded=True,
        inputs=[
            _doc_dataset(
                InputDataset, candidate_dataset_name(candidate), release.candidate, kind_of(candidate)
            )
        ],
        outputs=[
            _doc_dataset(
                OutputDataset, f"releases/{release.case}/{release.release_id}", digest, kind_of(release)
            )
        ],
        run_facets={"factory_release": facet},
    )


def record_freeze(
    paths: FactoryPaths,
    man: CandidateManifest | CandidateManifestV2,
    *,
    trial: TrialSpec,
    run: RunRecord,
    chain: Sequence[DataManifest],
    index: ManifestIndex,
    now: datetime | None = None,
) -> int:
    """Append derivation, training and freeze events for a frozen candidate (idempotent)."""
    store = DocStore.for_paths(paths)
    split = index.get(man.split_manifest)
    if split is None:
        raise LineageError(f"split manifest {man.split_manifest} not found")
    events: list[RunEvent] = []
    for m in chain:
        if m.parents:
            events += derivation_events(m, index, store)
    events += training_events(trial, run, split)
    t = now or datetime.now(UTC)
    events += freeze_events(man, trial=trial, run=run, split=split, started_at=t, ended_at=t)
    return append_events(paths.lineage, events)


def dataset_edges(events: Iterable[Mapping[str, Any]]) -> set[tuple[str, str]]:
    """(input dataset, output dataset) pairs from completed runs, as 'namespace/name@version'."""

    def key(ds: Mapping[str, Any]) -> str:
        version = (ds.get("facets") or {}).get("version", {}).get("datasetVersion", "")
        return f"{ds['namespace']}/{ds['name']}@{version}"

    edges: set[tuple[str, str]] = set()
    for e in events:
        if e.get("eventType") != "COMPLETE":
            continue
        for i in e.get("inputs") or []:
            for o in e.get("outputs") or []:
                edges.add((key(i), key(o)))
    return edges
