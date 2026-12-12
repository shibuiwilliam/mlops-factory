"""V08: a new contract version (candidate.v3) next to v1 and v2, and reading the versions apart.

V08-S1: v1's files and checks are unchanged; the new version can express an additional (seventh) case and
an execution target (local, container, remote; os, arch, image pinned by digest, endpoint by id; the device
widened to cuda), and carries the id, kind and distribution digest of every plugin the candidate uses.
The v1 side is checked here through the registry and the schemas, and on frozen candidates in
`tests/integration/test_c03_v1_still_verifies.py`.
"""

from __future__ import annotations

import copy
import json
import tempfile
from pathlib import Path
from typing import Any, get_args

import jsonschema
import pytest
from pydantic import ValidationError

from mlops_factory.canonical import canonical_bytes
from mlops_factory.contracts.base import CASES, OPEN_CASE_ID_PATTERN, RESERVED_CASE_IDS, CaseId, Digest
from mlops_factory.contracts.manifests import (
    ENDPOINT_ID_PATTERN,
    IMAGE_REF_PATTERN,
    PLUGIN_ID_PATTERN,
    CandidateManifest,
    CandidateManifestV2,
    CandidateManifestV3,
    PluginKindRef,
    platform_os,
)
from mlops_factory.contracts.registry import (
    CANDIDATE_MODELS,
    DocumentError,
    export_schemas,
    load_document,
    parse_candidate,
    parse_candidate_any,
    parse_document,
    parse_trial,
)
from mlops_factory.contracts.v1_guard import load_v1_digests, verify_v1
from mlops_factory.plugins import manifest as plugin_manifest
from mlops_factory.testing import examples as ex

ROOT = Path(__file__).resolve().parents[2]
SCHEMAS = ROOT / "contracts/schemas/v1"
D1, D2, D3, D4, D5 = ("sha256:" + c * 64 for c in "12345")
SEVENTH = "churn_risk"  # a fictional seventh case: not one of the six of CaseId


def candidate_v2() -> dict[str, Any]:
    doc = copy.deepcopy(ex.candidate())
    doc["schema_version"] = "factory.candidate/v2"
    del doc["dvc_lock"]
    doc["artifacts"] = [{"path": "model.ubj", "digest": D3, "loader": "xgboost_ubj"}]
    doc["inference_backend"] = {
        "kind": "xgboost",
        "library": "xgboost",
        "version": "3.4.1",
        "format": "ubjson",
    }
    doc["pipeline"] = {
        "engine": "temporal",
        "workflow_id": "wf-anomaly-1",
        "stage_cache_keys": {"train": D1, "predict_dev": D2},
        "code_digest": D3,
    }
    return doc


def candidate_v3(**changes: Any) -> dict[str, Any]:
    """A v3 candidate produced locally on an Apple silicon Mac, without plugins."""
    doc = candidate_v2()
    doc["schema_version"] = "factory.candidate/v3"
    doc["execution"] = {"kind": "local", "os": "darwin", "arch": "arm64"}
    doc["plugins"] = []
    doc.update(changes)
    return doc


def container_v3(**changes: Any) -> dict[str, Any]:
    """A v3 candidate produced in a Linux arm64 container on CUDA, with two plugins."""
    defaults: dict[str, Any] = {
        "environment": {
            "python": "3.12.9",
            "platform": "Linux-6.8.0-aarch64-with-glibc2.39",
            "machine": "aarch64",
            "device": "cuda",
        },
        "execution": {
            "kind": "container",
            "os": "linux",
            "arch": "arm64",
            "image": {"ref": "ghcr.io/example/factory-runner:2026.12", "digest": D4},
        },
        "plugins": [
            {"id": "torch-tabular", "kind": "backend", "distribution_digest": D5},
            {"id": "churn-case", "kind": "case", "distribution_digest": D1},
        ],
    }
    return candidate_v3(**{**defaults, **changes})


def _with(doc: dict[str, Any], path: str, value: Any) -> dict[str, Any]:
    out = copy.deepcopy(doc)
    target: Any = out
    parts = path.split(".")
    for part in parts[:-1]:
        target = target[part]
    if value is _DELETE:
        del target[parts[-1]]
    else:
        target[parts[-1]] = value
    return out


_DELETE = object()


def _error(doc: Any, *, reader: Any = parse_document) -> str:
    with pytest.raises(DocumentError) as err:
        reader(doc)
    return str(err.value)


# ----------------------------------------------------------------------------- v1 is unchanged


def test_v1_artifacts_still_match_their_digest_list() -> None:
    report = verify_v1(ROOT)
    assert report.ok and report.changed == () and report.missing == ()
    listed = load_v1_digests()
    # the new version adds a schema file next to v1's; nothing of v1 names it or was re-listed
    assert "contracts/schemas/v1/candidate.v3.schema.json" not in listed
    assert "contracts/schemas/v1/candidate.v1.schema.json" in listed


def test_v1_and_v2_models_keep_the_closed_case_and_device() -> None:
    assert get_args(CaseId) == CASES and len(CASES) == 6
    # (V16) a record of v1 and v2 names the case in either naming (the contracts of v1 keep `CaseId`)
    for model in (CandidateManifest, CandidateManifestV2):
        assert get_args(model.model_fields["case"].annotation) == (*CASES, *(f"{c}_demo" for c in CASES))
    # a seventh case is refused by v1 and v2, a cuda device too
    assert "case" in _error({**ex.candidate(), "case": SEVENTH})
    assert "case" in _error({**candidate_v2(), "case": SEVENTH})
    assert "device" in _error(_with(ex.candidate(), "environment.device", "cuda"))
    assert "device" in _error(_with(candidate_v2(), "environment.device", "cuda"))
    # and the v2-only/v3-only fields are not accepted by the older versions
    for extra in ("execution", "plugins"):
        assert "Extra inputs are not permitted" in _error({**candidate_v2(), extra: candidate_v3()[extra]})


def test_v1_case_contracts_still_load_as_v1() -> None:
    for case in CASES:
        for kind in ("business", "data", "evaluation", "experiment", "deployment", "autonomy"):
            doc = load_document(ROOT / f"contracts/cases/{case}/{kind}.yaml")
            assert doc.schema_version == f"factory.contract.{kind}/v1"
            assert doc.model_dump()["case"] == case


def test_committed_v1_and_v2_schemas_are_what_the_models_export() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        exported = {p.name: p.read_bytes() for p in export_schemas(Path(tmp)).values()}
    for name in ("candidate.v1.schema.json", "candidate.v2.schema.json", "trial.v1.schema.json"):
        assert exported[name] == (SCHEMAS / name).read_bytes(), name


# ----------------------------------------------------------------------------- v3 round trip


def test_candidate_v3_round_trips_with_a_stable_digest() -> None:
    doc = parse_document(container_v3())
    assert type(doc) is CandidateManifestV3
    assert doc.execution.kind == "container" and doc.execution.image is not None
    assert doc.environment.device == "cuda"
    again = parse_document(json.loads(canonical_bytes(doc)))
    assert again == doc and again.content_digest() == doc.content_digest()
    shuffled = dict(reversed(list(container_v3().items())))
    assert parse_document(shuffled).content_digest() == doc.content_digest()
    # each new field is part of the identity of the candidate
    for path, value in (
        ("execution.image.digest", D2),
        ("execution.arch", "x86_64"),
        ("plugins", [{"id": "torch-tabular", "kind": "backend", "distribution_digest": D2}]),
        ("case", SEVENTH),
    ):
        changed = _with(container_v3(), path, value)
        if path == "execution.arch":
            changed = _with(changed, "environment.machine", "x86_64")
        assert parse_document(changed).content_digest() != doc.content_digest(), path


def test_candidate_v3_fields_are_v2_plus_execution_and_plugins() -> None:
    v2, v3 = set(CandidateManifestV2.model_fields), set(CandidateManifestV3.model_fields)
    assert v2 - v3 == set() and v3 - v2 == {"execution", "plugins"}
    widened = {"schema_version", "case", "environment"}
    for name in v2 - widened:
        assert (
            CandidateManifestV2.model_fields[name].annotation
            == CandidateManifestV3.model_fields[name].annotation
        )
    assert not issubclass(CandidateManifestV3, CandidateManifestV2 | CandidateManifest)
    assert "dvc_lock" in _error({**candidate_v3(), "dvc_lock": None})
    assert "Field required" in _error(_with(candidate_v3(), "plugins", _DELETE))
    assert "Field required" in _error(_with(candidate_v3(), "execution", _DELETE))


# ----------------------------------------------------------------------------- an open case id


@pytest.mark.parametrize("case", [*CASES, SEVENTH, "c7", "case_7", "x" * 32])
def test_v3_accepts_the_six_cases_and_new_ones(case: str) -> None:
    doc = parse_candidate_any(candidate_v3(case=case))
    assert type(doc) is CandidateManifestV3 and doc.case == case


@pytest.mark.parametrize(
    "case", ["a", "Anomaly", "fraud-2", "7th", "case_", "_case", "x" * 33, "../vision", "nlp/x", "café", ""]
)
def test_v3_refuses_a_case_id_outside_the_pattern(case: str) -> None:
    assert "case" in _error(candidate_v3(case=case))


@pytest.mark.parametrize(
    "case",
    ["class", "import", "match", "case", "type", "async", "quick", "eda", "html", "replay", "common", "test"],
)
def test_v3_refuses_reserved_case_ids(case: str) -> None:
    assert "reserved name" in _error(candidate_v3(case=case))


def test_reserved_case_ids_cover_python_keywords_and_spare_the_six_cases() -> None:
    import keyword
    import re

    fitting = {w for w in (*keyword.kwlist, *keyword.softkwlist) if re.fullmatch(OPEN_CASE_ID_PATTERN, w)}
    assert fitting <= RESERVED_CASE_IDS, sorted(fitting - RESERVED_CASE_IDS)
    assert not RESERVED_CASE_IDS & set(CASES)
    assert all(re.fullmatch(OPEN_CASE_ID_PATTERN, w) for w in RESERVED_CASE_IDS)  # no dead entries


def test_open_case_pattern_is_a_subset_of_safe_names() -> None:
    import re

    for case in (*CASES, SEVENTH):
        assert re.fullmatch(OPEN_CASE_ID_PATTERN, case) and case.isidentifier()


def test_v3_schema_accepts_a_seventh_case_that_the_v1_schema_refuses() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        written = {v: json.loads(p.read_text()) for v, p in export_schemas(Path(tmp)).items()}
    v3_schema, v1_schema = written["factory.candidate/v3"], written["factory.candidate/v1"]
    jsonschema.Draft202012Validator(v3_schema).validate(container_v3(case=SEVENTH))
    jsonschema.Draft202012Validator(v3_schema).validate(candidate_v3())
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.Draft202012Validator(v1_schema).validate({**ex.candidate(), "case": SEVENTH})
    with pytest.raises(jsonschema.ValidationError):  # the JSON schema also refuses an unknown target kind
        jsonschema.Draft202012Validator(v3_schema).validate(_with(candidate_v3(), "execution.kind", "k8s"))


# ----------------------------------------------------------------------------- execution target and device


@pytest.mark.parametrize(
    ("execution", "fragment"),
    [
        ({"kind": "kubernetes", "os": "linux", "arch": "arm64"}, "kind"),
        ({"kind": "local", "os": "windows", "arch": "arm64"}, "os"),
        ({"kind": "local", "os": "darwin", "arch": "riscv64"}, "arch"),
        ({"kind": "container", "os": "linux", "arch": "arm64"}, "needs image"),
        ({"kind": "container", "os": "linux", "arch": "arm64", "image": {"ref": "runner:1"}}, "digest"),
        (
            {
                "kind": "container",
                "os": "linux",
                "arch": "arm64",
                "image": {"ref": "runner:1", "digest": "sha256:z"},
            },
            "String should match",
        ),
        (
            {
                "kind": "container",
                "os": "linux",
                "arch": "arm64",
                "image": {"ref": f"runner@{D4}", "digest": D4},
            },
            "String should match",
        ),
        (
            {"kind": "container", "os": "linux", "arch": "arm64", "image": {"ref": "Runner:1", "digest": D4}},
            "String should match",
        ),
        (
            {
                "kind": "container",
                "os": "darwin",
                "arch": "arm64",
                "image": {"ref": "runner:1", "digest": D4},
            },
            "runs linux",
        ),
        (
            {
                "kind": "container",
                "os": "linux",
                "arch": "arm64",
                "image": {"ref": "runner:1", "digest": D4},
                "endpoint_id": "gpu-1",
            },
            "no endpoint_id",
        ),
        (
            {"kind": "local", "os": "darwin", "arch": "arm64", "image": {"ref": "r:1", "digest": D4}},
            "no image",
        ),
        ({"kind": "local", "os": "darwin", "arch": "arm64", "endpoint_id": "gpu-1"}, "no endpoint_id"),
        ({"kind": "remote", "os": "linux", "arch": "arm64"}, "needs endpoint_id"),
        (
            {"kind": "remote", "os": "linux", "arch": "arm64", "endpoint_id": "https://host/run"},
            "String should match",
        ),
        ({"kind": "local", "os": "darwin", "arch": "arm64", "region": "x"}, "Extra inputs are not permitted"),
    ],
)
def test_execution_target_refuses_inconsistent_targets(execution: dict[str, Any], fragment: str) -> None:
    linux = {"python": "3.12.9", "platform": "Linux-6.8-aarch64", "machine": "aarch64", "device": "cpu"}
    doc = candidate_v3(execution=execution)
    if execution["os"] == "linux":
        doc["environment"] = linux
    assert fragment in _error(doc)


@pytest.mark.parametrize(
    "endpoint",
    [
        "admin:hunter2",
        "evil.example.com:443",
        "10.0.0.1:22",
        "user.token:abcd1234",
        "https://host/run",
        "user@host",
        "gpu/1",
        "gpu.1",
        "GPU-1",
        "g",
        "gpu-",
    ],
)
def test_remote_endpoint_id_is_a_name_not_an_address_or_a_secret(endpoint: str) -> None:
    linux = {"python": "3.12.9", "platform": "Linux-6.8-aarch64", "machine": "aarch64", "device": "cpu"}
    execution = {"kind": "remote", "os": "linux", "arch": "arm64", "endpoint_id": endpoint}
    assert "String should match" in _error(candidate_v3(execution=execution, environment=linux))


def test_endpoint_id_pattern_excludes_address_and_credential_characters() -> None:
    import re

    for ch in ":./@":
        assert ch not in ENDPOINT_ID_PATTERN
    assert re.fullmatch(ENDPOINT_ID_PATTERN, "batch-arm-1") and re.fullmatch(ENDPOINT_ID_PATTERN, "gpu-1")


def test_the_json_schema_is_documentation_weaker_than_the_model() -> None:
    """Recorded on purpose: cross-field rules and reserved names are checked by the model only."""
    with tempfile.TemporaryDirectory() as tmp:
        schema = json.loads(export_schemas(Path(tmp))["factory.candidate/v3"].read_text())
    validator = jsonschema.Draft202012Validator(schema)
    weaker = [
        _with(container_v3(), "execution.image", None),
        _with(container_v3(), "environment.device", "mps"),
        candidate_v3(case="class"),
    ]
    for doc in weaker:
        validator.validate(doc)  # the schema lets it through
        with pytest.raises(DocumentError):
            parse_document(doc)  # the model refuses it
    assert "model is the validator" in (CandidateManifestV3.__doc__ or "")


@pytest.mark.parametrize(
    ("execution", "environment"),
    [
        ({"kind": "local", "os": "darwin", "arch": "arm64"}, ("macOS-27.2-arm64-arm-64bit", "arm64", "mps")),
        (
            {"kind": "local", "os": "linux", "arch": "x86_64"},
            ("Linux-6.8-x86_64-with-glibc2.39", "x86_64", "cuda"),
        ),
        (
            {
                "kind": "container",
                "os": "linux",
                "arch": "x86_64",
                "image": {"ref": "localhost:5000/f/r", "digest": D4},
            },
            ("Linux-6.8-x86_64", "AMD64", "cpu"),
        ),
        (
            {"kind": "remote", "os": "linux", "arch": "arm64", "endpoint_id": "batch-arm-1"},
            ("Linux-6.8", "aarch64", "cpu"),
        ),
        (
            {
                "kind": "remote",
                "os": "linux",
                "arch": "arm64",
                "endpoint_id": "batch-arm-1",
                "image": {"ref": "ghcr.io/example/runner:1", "digest": D4},
            },
            ("Linux-6.8", "aarch64", "cuda"),
        ),
    ],
)
def test_execution_target_accepts_consistent_targets(
    execution: dict[str, Any], environment: tuple[str, ...]
) -> None:
    platform, machine, device = environment
    env = {"python": "3.12.9", "platform": platform, "machine": machine, "device": device}
    doc = parse_candidate_any(candidate_v3(execution=execution, environment=env))
    assert isinstance(doc, CandidateManifestV3)
    assert (doc.execution.kind, doc.execution.os, doc.execution.arch) == (
        execution["kind"],
        execution["os"],
        execution["arch"],
    )
    assert doc.environment.device == device


@pytest.mark.parametrize(
    ("environment", "fragment"),
    [
        (("macOS-27.2-arm64", "x86_64", "cpu"), "contradicts execution.arch"),
        (("macOS-27.2-arm64", "sparc", "cpu"), "not a known architecture"),
        (("Linux-6.8-aarch64", "arm64", "cpu"), "contradicts execution.os"),
        (("Windows-11", "arm64", "cpu"), "contradicts execution.os"),
        (("macOS-27.2-arm64", "arm64", "cuda"), "'cuda' needs execution.os 'linux'"),
        (("macOS-27.2-arm64", "arm64", "tpu"), "device"),
    ],
)
def test_environment_must_agree_with_the_local_mac_target(
    environment: tuple[str, ...], fragment: str
) -> None:
    platform, machine, device = environment
    env = {"python": "3.12.9", "platform": platform, "machine": machine, "device": device}
    assert fragment in _error(candidate_v3(environment=env))


def test_mps_needs_darwin() -> None:
    doc = _with(container_v3(), "environment.device", "mps")
    assert "'mps' needs execution.os 'darwin'" in _error(doc)


@pytest.mark.parametrize(
    ("platform", "family"),
    [
        ("macOS-27.2-arm64-arm-64bit", "darwin"),
        ("Darwin-24.1.0", "darwin"),
        ("Linux-6.8", "linux"),
        ("FreeBSD", None),
    ],
)
def test_platform_os_reads_the_platform_family(platform: str, family: str | None) -> None:
    assert platform_os(platform) == family


# ----------------------------------------------------------------------------- plugins


def test_v3_carries_the_plugin_id_kind_and_distribution_digest() -> None:
    doc = parse_candidate_any(container_v3())
    assert isinstance(doc, CandidateManifestV3)
    # kept in id order whatever the writer's order, so the digest does not depend on it
    assert [(p.id, p.kind, p.distribution_digest) for p in doc.plugins] == [
        ("churn-case", "case", D1),
        ("torch-tabular", "backend", D5),
    ]
    reordered = container_v3(plugins=list(reversed(container_v3()["plugins"])))
    assert parse_document(reordered).content_digest() == doc.content_digest()
    assert parse_candidate_any(candidate_v3()).plugins == []  # type: ignore[union-attr]


def test_v3_records_the_digest_that_the_plugin_host_computes(tmp_path: Path) -> None:
    root = tmp_path / "churn-case"
    root.mkdir()
    (root / "plugin.py").write_text("def main() -> None:\n    pass\n")
    manifest = {
        "schema_version": "factory.plugin-manifest/v1",
        "id": "churn-case",
        "version": "0.1.0",
        "api_version": 1,
        "kind": "case",
        "problems": ["binary_classification"],
        "formats": ["json"],
        "device": "cpu",
        "network": False,
        "deterministic": True,
        "isolation": {"process": "separate", "max_seconds": 60, "max_output_bytes": 1024},
        "entry": "plugin.py",
    }
    (root / "factory-plugin.json").write_text(json.dumps(manifest))
    digest = plugin_manifest.digest_plugin_root(root)
    ref = {"id": manifest["id"], "kind": manifest["kind"], "distribution_digest": digest}
    doc = parse_candidate_any(candidate_v3(case=SEVENTH, plugins=[ref]))
    assert isinstance(doc, CandidateManifestV3)
    assert doc.plugins[0].distribution_digest == digest and doc.plugins[0].id == "churn-case"


@pytest.mark.parametrize(
    ("plugin", "fragment"),
    [
        (
            {"id": "torch-tabular", "kind": "backend", "distribution_digest": "sha256:abc"},
            "String should match",
        ),
        (
            {"id": "torch-tabular", "kind": "backend", "distribution_digest": "md5:" + "0" * 32},
            "String should match",
        ),
        ({"id": "Torch", "kind": "backend", "distribution_digest": D1}, "String should match"),
        ({"id": "torch_tabular", "kind": "backend", "distribution_digest": D1}, "String should match"),
        ({"id": "ab", "kind": "backend", "distribution_digest": D1}, "String should match"),
        ({"id": "torch-tabular", "kind": "notebook", "distribution_digest": D1}, "kind"),
        ({"id": "torch-tabular", "kind": "backend"}, "Field required"),
        ({"id": "torch-tabular", "kind": "backend", "distribution_digest": D1, "path": "x"}, "Extra inputs"),
    ],
)
def test_plugin_ref_refuses_bad_values(plugin: dict[str, Any], fragment: str) -> None:
    assert fragment in _error(candidate_v3(plugins=[plugin]))


def test_a_plugin_id_appears_once() -> None:
    twice = [
        {"id": "torch-tabular", "kind": "backend", "distribution_digest": D1},
        {"id": "torch-tabular", "kind": "backend", "distribution_digest": D2},
    ]
    assert "plugin ids must be unique" in _error(candidate_v3(plugins=twice))


def test_mirrored_plugin_types_equal_the_plugin_manifest() -> None:
    """contracts (kernel) may not import plugins: the id pattern and kinds are mirrored and must agree."""

    def pattern(annotated: Any) -> str:
        return next(m.pattern for m in annotated.__metadata__ if getattr(m, "pattern", None))

    assert pattern(plugin_manifest.PluginId) == PLUGIN_ID_PATTERN
    assert get_args(PluginKindRef) == plugin_manifest.PLUGIN_KINDS
    assert pattern(plugin_manifest.Digest) == pattern(Digest)


def test_image_ref_pattern_has_no_digest_part() -> None:
    import re

    for ok in ("runner", "runner:1", "ghcr.io/example/runner:2026.12", "localhost:5000/f/r", "a/b/c:v1.2-rc"):
        assert re.fullmatch(IMAGE_REF_PATTERN, ok), ok
    for bad in (f"runner@{D1}", "Runner", "/runner", "runner:", "run ner", "runner:-x"):
        assert not re.fullmatch(IMAGE_REF_PATTERN, bad), bad


# ----------------------------------------------------------------------------- reading the versions apart


def test_registry_dispatches_candidates_by_schema_version() -> None:
    v1, v2, v3 = ex.candidate(), candidate_v2(), candidate_v3()
    assert [type(parse_candidate_any(d)) for d in (v1, v2, v3)] == list(CANDIDATE_MODELS)
    assert list(CANDIDATE_MODELS) == [CandidateManifest, CandidateManifestV2, CandidateManifestV3]
    # the reader of v1 and v2 (callers that predate v3) is unchanged for them and refuses v3 up front
    assert type(parse_candidate(v1)) is CandidateManifest and type(parse_candidate(v2)) is CandidateManifestV2
    msg = _error(v3, reader=parse_candidate)
    assert "'factory.candidate/v3'" in msg and "for this reader" in msg
    # a v1 document read through the new reader keeps its digest
    assert parse_candidate_any(v1).content_digest() == parse_document(v1).content_digest()


def test_each_version_refuses_the_others() -> None:
    assert "expected CandidateManifestV2, got CandidateManifestV3" in _error(
        candidate_v3(), reader=lambda d: parse_document(d, expect=CandidateManifestV2)
    )
    assert "expected CandidateManifestV3, got CandidateManifestV2" in _error(
        candidate_v2(), reader=lambda d: parse_document(d, expect=CandidateManifestV3)
    )
    with pytest.raises(ValidationError):
        CandidateManifestV3.model_validate(candidate_v2())
    with pytest.raises(ValidationError):
        CandidateManifestV2.model_validate(candidate_v3())
    # relabelling a v3 document as v2 does not smuggle the new fields across
    assert "Extra inputs are not permitted" in _error(
        {**candidate_v3(), "schema_version": "factory.candidate/v2"}
    )
    assert "Field required" in _error({**candidate_v2(), "schema_version": "factory.candidate/v3"})


def test_unknown_versions_and_other_documents_are_refused() -> None:
    for version in ("factory.candidate/v4", "factory.candidate/v0", "factory.candidate/v3.1"):
        for reader in (parse_candidate_any, parse_candidate, parse_document):
            assert f"unknown schema_version {version!r}" in _error(
                {**candidate_v3(), "schema_version": version}, reader=reader
            )
    assert "expected a candidate document" in _error(ex.experiment(), reader=parse_candidate_any)
    assert "expected a candidate document" in _error(ex.run_record(), reader=parse_candidate_any)
    # the trial reader is not widened by the new candidate version
    with pytest.raises(DocumentError, match="expected a trial document"):
        parse_trial(candidate_v3())


# ----------------------------------------------------------------------------- the schema file


def test_v3_schema_is_exported_next_to_v1() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        written = export_schemas(Path(tmp))
        path = written["factory.candidate/v3"]
        assert path.name == "candidate.v3.schema.json"
        schema = json.loads(path.read_text())
    assert schema["$id"] == "https://mlops-factory.local/schemas/factory.candidate/v3.json"
    assert schema["properties"]["schema_version"]["const"] == "factory.candidate/v3"
    assert schema["additionalProperties"] is False
    assert schema["properties"]["case"]["pattern"] == OPEN_CASE_ID_PATTERN
    assert {"execution", "plugins", "environment"} <= set(schema["required"])
    assert "dvc_lock" not in schema["properties"]
    target = schema["$defs"]["ExecutionTarget"]
    assert target["properties"]["kind"]["enum"] == ["local", "container", "remote"]
    assert schema["$defs"]["EnvironmentRefV3"]["properties"]["device"]["enum"] == ["cpu", "mps", "cuda"]
    assert schema["$defs"]["PluginRef"]["properties"]["id"]["pattern"] == PLUGIN_ID_PATTERN


def test_committed_v3_schema_matches_the_export() -> None:
    """The committed copy (`factory schema export`) is what the model exports: no schema drift."""
    committed = SCHEMAS / "candidate.v3.schema.json"
    assert committed.is_file(), "contracts/schemas/v1/candidate.v3.schema.json is not committed"
    with tempfile.TemporaryDirectory() as tmp:
        exported = export_schemas(Path(tmp))["factory.candidate/v3"].read_bytes()
    assert committed.read_bytes() == exported
