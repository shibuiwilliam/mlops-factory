"""Document loading, schema dispatch, JSON Schema export and reference checks (C01).

- YAML is read with a SafeLoader subclass that also rejects duplicate keys;
  no Python object can be constructed from YAML.
- `schema_version` selects the model. Unknown versions are rejected; an older
  version is accepted only through an explicit migration (none exist for v1).
- Versions added in M7 (C03: candidate.v2, trial.v2, experiment contract v2, pipeline.spec.v1) are
  registered next to v1 and never replace it: a v1 document still parses as v1, and a reader that
  expects one version rejects the other (`parse_candidate` etc. read either explicitly). Their
  schemas are exported into the same directory as v1's; the v1 files are byte-identical
  (`v1_guard` lists their digests).
- candidate.v3 (V08, M17: open case id, device, execution target, plugins) is added the same way. A
  reader names the versions it reads: `parse_candidate` still reads v1 and v2 only (its callers predate
  v3) and refuses a v3 document before validating it; `parse_candidate_any` reads all three.
"""

from __future__ import annotations

import importlib
import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, get_args

import yaml
from pydantic import ValidationError

from mlops_factory.canonical import CanonicalError, canonical_bytes, is_digest, loads_strict
from mlops_factory.contracts.base import FactoryModel
from mlops_factory.contracts.contracts import (
    CONTRACT_MODELS,
    CONTRACT_V2_MODELS,
    EvaluationContract,
    ExperimentContract,
    ExperimentContractV2,
)
from mlops_factory.contracts.experiment_diff import tuning_problems
from mlops_factory.contracts.manifests import (
    MANIFEST_MODELS,
    MANIFEST_V2_MODELS,
    MANIFEST_V3_MODELS,
    CandidateManifest,
    CandidateManifestV2,
    CandidateManifestV3,
    TrialSpec,
    TrialSpecV2,
)
from mlops_factory.contracts.pipeline_spec import PIPELINE_MODELS
from mlops_factory.contracts.tasks import TaskSpec


class DocumentError(ValueError):
    pass


class _StrictSafeLoader(yaml.SafeLoader):
    pass


def _construct_mapping(loader: yaml.SafeLoader, node: yaml.MappingNode, deep: bool = False) -> Any:
    seen: set[Any] = set()
    for key_node, _value in node.value:
        key = loader.construct_object(key_node, deep=deep)  # type: ignore[no-untyped-call]
        if key in seen:
            raise DocumentError(f"duplicate YAML key {key!r} at line {key_node.start_mark.line + 1}")
        seen.add(key)
    return loader.construct_mapping(node, deep=deep)


_StrictSafeLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_mapping)


def load_yaml(text: str) -> Any:
    try:
        return yaml.load(text, Loader=_StrictSafeLoader)  # noqa: S506 - SafeLoader subclass
    except yaml.YAMLError as exc:
        raise DocumentError(f"invalid YAML: {exc}") from exc


def read_document(path: Path) -> Any:
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".json":
        try:
            return loads_strict(text)
        except (CanonicalError, json.JSONDecodeError) as exc:
            raise DocumentError(f"{path}: {exc}") from exc
    return load_yaml(text)


SCHEMA_PREFIX = "factory."
MODELS: dict[str, type[FactoryModel]] = {}
_ALL: dict[str, type[FactoryModel]] = {
    **CONTRACT_MODELS,
    **MANIFEST_MODELS,
    "task": TaskSpec,
    **CONTRACT_V2_MODELS,
    **MANIFEST_V2_MODELS,
    **PIPELINE_MODELS,
    **MANIFEST_V3_MODELS,
}
for _model in _ALL.values():
    _version: str = _model.model_fields["schema_version"].annotation.__args__[0]  # type: ignore[union-attr]
    MODELS[_version] = _model
# Documents defined outside the contracts package, imported only when a document of that version is
# read or schemas are exported, so importing the registry does not load them (explanation reports
# are lineage documents attached to candidates, E01/ADR-0043; a stage process must not load the
# explainer just because it reads a contract).
LAZY_MODELS: dict[str, str] = {
    "factory.explanation.report/v1": "mlops_factory.explain.contracts:ExplanationReport",
    # A/B plans and reports (S06, ADR-0049): fixed before an experiment starts, re-derived on read
    "factory.abtest.plan/v1": "mlops_factory.abtest.plan:ABPlan",
    "factory.abtest.report/v1": "mlops_factory.abtest.report:ABReport",
    # the online experiment document the router reads next to the route (S09, ADR-0053)
    "factory.runtime.experiment/v1": "mlops_factory.abtest.online:ExperimentDoc",
    # the contract versions that take the `<case>_demo` ids (V15, ADR-0086); v1 and the M7 experiment v2
    # keep the old ids and are unchanged. See `contracts.demo_contracts`.
    "factory.contract.business/v2": "mlops_factory.contracts.demo_contracts:BusinessContractV2",
    "factory.contract.data/v2": "mlops_factory.contracts.demo_contracts:DataContractV2",
    "factory.contract.evaluation/v2": "mlops_factory.contracts.demo_contracts:EvaluationContractV2",
    "factory.contract.deployment/v2": "mlops_factory.contracts.demo_contracts:DeploymentContractV2",
    "factory.contract.autonomy/v2": "mlops_factory.contracts.demo_contracts:AutonomyContractV2",
    "factory.contract.experiment/v3": "mlops_factory.contracts.demo_contracts:ExperimentContractV3",
    "factory.contract.experiment/v4": "mlops_factory.contracts.demo_contracts:ExperimentContractV4",
}


def model_for(version: str) -> type[FactoryModel] | None:
    """The model of a schema version (a lazy one is imported and cached on first use)."""
    model = MODELS.get(version)
    if model is None and version in LAZY_MODELS:
        module, _, name = LAZY_MODELS[version].partition(":")
        model = getattr(importlib.import_module(module), name)
        assert isinstance(model, type) and issubclass(model, FactoryModel)
        if model.model_fields["schema_version"].annotation.__args__[0] != version:  # type: ignore[union-attr]
            raise DocumentError(f"{LAZY_MODELS[version]} does not define {version}")
        MODELS[version] = model
    return model


# (from_version) -> (to_version, migrate). v1 has no predecessors.
MIGRATIONS: dict[str, tuple[str, Callable[[dict[str, Any]], dict[str, Any]]]] = {}


DEMO_MODULE = "mlops_factory.contracts.demo_contracts"


def _is_demo_version_of(model: type[FactoryModel], expect: type[FactoryModel]) -> bool:
    """True when `model` is the version of the contract `expect` that takes the `<case>_demo` ids (V16).

    `expect=EvaluationContract` reads "the evaluation contract of a case": the file of an old id is the v1
    document, the file of a `<case>_demo` id the v2 document (`demo_contracts`, a subclass with the same
    fields and values). Only a model of that module qualifies, and only through its direct parent, so the
    other versions (the M7 experiment v2 is not the parent of experiment v3) are still told apart."""
    return model.__module__ == DEMO_MODULE and expect in model.__bases__


def parse_document(data: Any, *, expect: type[FactoryModel] | None = None) -> FactoryModel:
    if not isinstance(data, Mapping):
        raise DocumentError("document must be a mapping")
    version = data.get("schema_version")
    if not isinstance(version, str):
        raise DocumentError("missing schema_version")
    while version in MIGRATIONS:
        version, migrate = MIGRATIONS[version]
        data = migrate(dict(data))
    model = model_for(version)
    if model is None:
        raise DocumentError(f"unknown schema_version {version!r}")
    if expect is not None and model is not expect and not _is_demo_version_of(model, expect):
        raise DocumentError(f"expected {expect.__name__}, got {model.__name__}")
    try:
        doc = model.model_validate(data)
    except ValidationError as exc:
        raise DocumentError(_short_errors(exc)) from exc
    try:
        canonical_bytes(doc)
    except CanonicalError as exc:
        raise DocumentError(str(exc)) from exc
    return doc


def _version_of(model: type[FactoryModel]) -> str:
    """The `schema_version` literal of a document model."""
    (version,) = get_args(model.model_fields["schema_version"].annotation)
    return str(version)


def _family(version: str) -> str:
    return version.rpartition("/")[0]


def _parse_either(data: Any, v1: type[FactoryModel], v2: type[FactoryModel], what: str) -> FactoryModel:
    """Read a document of either version of `what` (by `schema_version`); no other model is accepted."""
    return _parse_versions(data, (v1, v2), what)


def _parse_versions(data: Any, models: tuple[type[FactoryModel], ...], what: str) -> FactoryModel:
    """Read a document of one of `models` (chosen by `schema_version`); no other model is accepted.

    A registered version of the same document (same name before `/`) that this reader does not read is
    refused before validation, so a newer document never reaches a reader that would misread it."""
    accepted = {_version_of(m) for m in models}
    if isinstance(data, Mapping):
        version = data.get("schema_version")
        if (
            isinstance(version, str)
            and version not in accepted
            and _family(version) in {_family(v) for v in accepted}
            and model_for(version) is not None
        ):
            reads = ", ".join(sorted(accepted))
            raise DocumentError(f"unknown schema_version for this reader: {version!r} (it reads {reads})")
    doc = parse_document(data)
    if type(doc) not in models:
        raise DocumentError(f"expected a {what} document, got {type(doc).__name__}")
    return doc


def parse_candidate(data: Any) -> CandidateManifest | CandidateManifestV2:
    """A candidate of version v1 (M5, with `dvc_lock`) or v2 (Temporal provenance and backend).

    A v3 candidate is refused (see `parse_candidate_any`): the callers of this reader handle v1 and v2."""
    doc = _parse_either(data, CandidateManifest, CandidateManifestV2, "candidate")
    assert isinstance(doc, CandidateManifest | CandidateManifestV2)
    return doc


CANDIDATE_MODELS: tuple[type[FactoryModel], ...] = (
    CandidateManifest,
    CandidateManifestV2,
    CandidateManifestV3,
)
"""Every version of the candidate document, oldest first."""


def parse_candidate_any(data: Any) -> CandidateManifest | CandidateManifestV2 | CandidateManifestV3:
    """A candidate of any version: v1, v2, or v3 (V08: open case id, device, execution target, plugins)."""
    doc = _parse_versions(data, CANDIDATE_MODELS, "candidate")
    assert isinstance(doc, CandidateManifest | CandidateManifestV2 | CandidateManifestV3)
    return doc


def parse_trial(data: Any) -> TrialSpec | TrialSpecV2:
    doc = _parse_either(data, TrialSpec, TrialSpecV2, "trial")
    assert isinstance(doc, TrialSpec | TrialSpecV2)
    return doc


def _experiment_models() -> tuple[type[FactoryModel], ...]:
    """The four versions of the experiment contract: v1 and v2 (old ids), v3 and v4 (`<case>_demo` ids)."""
    return (
        ExperimentContract,
        ExperimentContractV2,
        _lazy("factory.contract.experiment/v3"),
        _lazy("factory.contract.experiment/v4"),
    )


def _lazy(version: str) -> type[FactoryModel]:
    model = model_for(version)
    assert model is not None
    return model


def parse_experiment_contract(
    data: Any, evaluation: EvaluationContract | None = None
) -> ExperimentContract | ExperimentContractV2:
    """An experiment contract of either version. A v2 document is also checked against the case's
    evaluation contract when one is given: the tuning objective is its primary metric and direction."""
    doc = _parse_versions(data, _experiment_models(), "experiment contract")
    assert isinstance(doc, ExperimentContract | ExperimentContractV2)
    if isinstance(doc, ExperimentContractV2):
        problems = tuning_problems(doc, evaluation)
        if problems:
            raise DocumentError("tuning: " + "; ".join(problems))
    return doc


def load_document(path: Path, *, expect: type[FactoryModel] | None = None) -> FactoryModel:
    try:
        return parse_document(read_document(path), expect=expect)
    except DocumentError as exc:
        raise DocumentError(f"{path.name}: {exc}") from exc


def _short_errors(exc: ValidationError) -> str:
    parts = []
    for err in exc.errors()[:8]:
        loc = ".".join(str(x) for x in err["loc"])
        parts.append(f"{loc}: {err['msg']}")
    return "; ".join(parts)


def export_schemas(out_dir: Path) -> dict[str, Path]:
    """Write one JSON Schema per document version. Returns version -> path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    for lazy in LAZY_MODELS:
        model_for(lazy)
    for version, model in sorted(MODELS.items()):
        schema = model.model_json_schema(mode="validation")
        schema["$id"] = f"https://mlops-factory.local/schemas/{version}.json"
        schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
        name = version.removeprefix(SCHEMA_PREFIX).replace("/", ".") + ".schema.json"
        path = out_dir / name
        path.write_text(json.dumps(schema, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
        written[version] = path
    return written


def schema_drift(committed_dir: Path, tmp_dir: Path) -> list[str]:
    """Names of schemas whose committed copy differs from the code (or is missing/extra)."""
    fresh = {p.name: p.read_text() for p in export_schemas(tmp_dir).values()}
    committed = {p.name: p.read_text() for p in committed_dir.glob("*.schema.json")}
    return sorted(n for n in fresh.keys() | committed.keys() if fresh.get(n) != committed.get(n))


def reference_digests(doc: FactoryModel) -> set[str]:
    """All digest-valued fields of a document (its outgoing references)."""
    found: set[str] = set()

    def walk(v: Any) -> None:
        if isinstance(v, str) and is_digest(v):
            found.add(v)
        elif isinstance(v, Mapping):
            for x in v.values():
                walk(x)
        elif isinstance(v, list | tuple):
            for x in v:
                walk(x)

    walk(doc.model_dump(mode="json"))
    # file digests describe content, not other documents; keep only document refs
    return found


def check_reference_graph(index: Mapping[str, FactoryModel]) -> list[str]:
    """Return problems in a digest-addressed document index.

    - an index key must equal the document's computed digest (no self-claimed digests)
    - a document must not reference itself
    - references among indexed documents must be acyclic
    """
    problems: list[str] = []
    for key, doc in index.items():
        if doc.content_digest() != key:
            problems.append(f"{key}: indexed digest does not match content")
        if key in reference_digests(doc):
            problems.append(f"{key}: references itself")
    graph = {k: reference_digests(d) & index.keys() for k, d in index.items()}
    state: dict[str, int] = {}

    def visit(node: str, stack: list[str]) -> None:
        state[node] = 1
        for nxt in sorted(graph[node]):
            if state.get(nxt) == 1:
                problems.append("cycle: " + " -> ".join([*stack, node, nxt]))
            elif state.get(nxt) is None:
                visit(nxt, [*stack, node])
        state[node] = 2

    for node in sorted(graph):
        if state.get(node) is None:
            visit(node, [])
    return problems
