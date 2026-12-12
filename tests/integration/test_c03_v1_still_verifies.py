"""C03-S1: v1 is unchanged by the new contract versions.

A candidate frozen as v1 (the toy project stands in for the M5 candidates; nothing here reads the
real `.factory/`) still verifies as v1, through the library and through `factory candidate verify`;
a tampered bundle still fails; a v2 candidate in the same store is not read as v1. The v1 artifacts
(schemas, case contracts, history, policy) match the committed digest list, and the v1 schemas are
byte-identical to what the models export today.

V08-S1 (M17) adds candidate.v3 next to them: the same v1 checks hold with v3 registered, a v3 candidate in
the store is verified neither as v1 nor as v2, and v1 documents read through the v3-aware reader keep
their type, digest and bytes.
"""

from __future__ import annotations

import copy
import hashlib
import json
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from mlops_factory.canonical import canonical_bytes, digest_bytes
from mlops_factory.cli.main import app
from mlops_factory.contracts.base import CASES
from mlops_factory.contracts.contracts import EvaluationContract, ExperimentContract
from mlops_factory.contracts.manifests import CandidateManifest, CandidateManifestV2, CandidateManifestV3
from mlops_factory.contracts.registry import (
    DocumentError,
    export_schemas,
    load_document,
    parse_candidate,
    parse_candidate_any,
    parse_document,
)
from mlops_factory.contracts.v1_guard import (
    DIGESTS_FILE,
    STRUCTURAL_EXCEPTIONS,
    TASK_SCHEMA,
    load_v1_digests,
    scan_v1_files,
    verify_v1,
)
from mlops_factory.lineage.docs import DocStore
from mlops_factory.lineage.freeze import FrozenCandidate, freeze, load_candidate, verify_candidate
from mlops_factory.lineage.toy import ToyProject, add_trial, build_toy_project, flip_byte
from mlops_factory.objects import object_dir
from mlops_factory.testing import examples as ex

ROOT = Path(__file__).resolve().parents[2]


def _sha(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _freeze_two(toy: ToyProject) -> list[FrozenCandidate]:
    add_trial(toy, model="npz")
    return [freeze(toy.paths, inp, toy.tracking) for inp in toy.trials]


@pytest.fixture(scope="module")
def frozen(tmp_path_factory: pytest.TempPathFactory) -> tuple[ToyProject, list[FrozenCandidate]]:
    toy = build_toy_project(tmp_path_factory.mktemp("c03"))
    return toy, _freeze_two(toy)


def _cli_verify(
    toy: ToyProject, digest: str, monkeypatch: pytest.MonkeyPatch, *, data: bool = False
) -> tuple[int, dict[str, Any]]:
    monkeypatch.chdir(toy.root)  # the CLI chdirs to the project root; the monkeypatch restores cwd
    args = ["candidate", "verify", digest, *(["--data"] if data else [])]
    result = CliRunner().invoke(app, args, env={"FACTORY_PROJECT_ROOT": str(toy.root)})
    return result.exit_code, json.loads(result.stdout)


# ----------------------------------------------------------------------------- v1 candidates


def test_v1_candidates_verify_as_v1(
    frozen: tuple[ToyProject, list[FrozenCandidate]], monkeypatch: pytest.MonkeyPatch
) -> None:
    toy, candidates = frozen
    assert len(candidates) == 2 and candidates[0].digest != candidates[1].digest
    for fc in candidates:
        assert fc.manifest.schema_version == "factory.candidate/v1"
        assert fc.manifest.dvc_lock is not None  # the v1 provenance: the DVC lock digest

        check = verify_candidate(toy.paths, fc.digest, data=True)
        assert check.ok, check.problems
        assert type(load_candidate(toy.paths, fc.digest)) is CandidateManifest

        code, out = _cli_verify(toy, fc.digest, monkeypatch, data=True)
        assert (code, out["ok"], out["problems"], out["candidate"]) == (0, True, [], fc.digest)


def test_v1_candidate_document_is_read_as_v1_with_an_unchanged_digest(
    frozen: tuple[ToyProject, list[FrozenCandidate]],
) -> None:
    toy, candidates = frozen
    for fc in candidates:
        raw = (object_dir(toy.paths.objects, fc.object_digest) / "candidate.json").read_bytes()
        assert digest_bytes(raw) == fc.digest
        doc = parse_candidate(json.loads(raw))
        assert type(doc) is CandidateManifest
        assert doc.content_digest() == fc.digest  # reading through the new dispatcher moves nothing
        assert canonical_bytes(doc) == raw  # and re-serializing gives the stored bytes
        with pytest.raises(Exception, match="expected CandidateManifestV2"):
            parse_document(json.loads(raw), expect=CandidateManifestV2)


def test_a_tampered_v1_bundle_still_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    toy = build_toy_project(tmp_path)
    fc = freeze(toy.paths, toy.inputs, toy.tracking)
    assert verify_candidate(toy.paths, fc.digest).ok
    artifact = object_dir(toy.paths.objects, fc.object_digest) / "artifacts" / "transform/scaler.npz"
    flip = flip_byte(artifact)
    try:
        check = verify_candidate(toy.paths, fc.digest)
        assert not check.ok and any("bundle" in p for p in check.problems)
        code, out = _cli_verify(toy, fc.digest, monkeypatch)
        assert code != 0 and out["ok"] is False
    finally:
        flip.restore()
    assert verify_candidate(toy.paths, fc.digest).ok


def test_a_v2_candidate_in_the_store_is_not_verified_as_v1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    toy = build_toy_project(tmp_path)
    fc = freeze(toy.paths, toy.inputs, toy.tracking)
    doc = copy.deepcopy(fc.manifest.model_dump(mode="json"))
    doc["schema_version"] = "factory.candidate/v2"
    del doc["dvc_lock"]
    d = "sha256:" + "5" * 64
    doc["inference_backend"] = {
        "kind": "legacy",
        "library": "mlops_factory",
        "version": "0",
        "format": "legacy",
    }
    doc["pipeline"] = {
        "engine": "temporal",
        "workflow_id": "wf-1",
        "stage_cache_keys": {"train": d},
        "code_digest": d,
    }
    v2 = parse_candidate(doc)
    assert isinstance(v2, CandidateManifestV2)
    v2_digest = DocStore.for_paths(toy.paths).put(v2)
    assert v2_digest != fc.digest

    check = verify_candidate(toy.paths, v2_digest)
    assert not check.ok
    assert any("CandidateManifestV2" in p for p in check.problems)
    code, out = _cli_verify(toy, v2_digest, monkeypatch)
    assert code != 0 and out["ok"] is False
    # the v1 candidate next to it is untouched
    assert verify_candidate(toy.paths, fc.digest).ok
    assert load_candidate(toy.paths, fc.digest) == fc.manifest


def _v3_from(fc: FrozenCandidate) -> dict[str, Any]:
    """A candidate.v3 document built from a frozen v1 candidate (a seventh case, a container, a plugin)."""
    doc = copy.deepcopy(fc.manifest.model_dump(mode="json"))
    d = "sha256:" + "6" * 64
    doc["schema_version"] = "factory.candidate/v3"
    del doc["dvc_lock"]
    doc["case"] = "churn_risk"
    doc["inference_backend"] = {
        "kind": "legacy",
        "library": "mlops_factory",
        "version": "0",
        "format": "legacy",
    }
    doc["pipeline"] = {
        "engine": "temporal",
        "workflow_id": "wf-1",
        "stage_cache_keys": {"train": d},
        "code_digest": d,
    }
    doc["environment"] = {"python": "3.12.9", "platform": "Linux-6.8", "machine": "aarch64", "device": "cpu"}
    doc["execution"] = {
        "kind": "container",
        "os": "linux",
        "arch": "arm64",
        "image": {"ref": "ghcr.io/example/runner:1", "digest": d},
    }
    doc["plugins"] = [{"id": "churn-case", "kind": "case", "distribution_digest": d}]
    return doc


def test_a_v3_candidate_in_the_store_is_verified_neither_as_v1_nor_as_v2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    toy = build_toy_project(tmp_path)
    fc = freeze(toy.paths, toy.inputs, toy.tracking)
    v3 = parse_candidate_any(_v3_from(fc))
    assert type(v3) is CandidateManifestV3 and v3.case == "churn_risk"
    with pytest.raises(DocumentError, match="for this reader"):
        parse_candidate(_v3_from(fc))  # the v1/v2 reader refuses it before validating
    v3_digest = DocStore.for_paths(toy.paths).put(v3)
    assert v3_digest != fc.digest

    check = verify_candidate(toy.paths, v3_digest)
    assert not check.ok and any("CandidateManifestV3" in p for p in check.problems)
    code, out = _cli_verify(toy, v3_digest, monkeypatch)
    assert code != 0 and out["ok"] is False
    # the v1 candidate next to it is untouched
    assert verify_candidate(toy.paths, fc.digest).ok
    assert load_candidate(toy.paths, fc.digest) == fc.manifest


def test_v1_candidates_read_through_the_v3_aware_reader_are_unchanged(
    frozen: tuple[ToyProject, list[FrozenCandidate]],
) -> None:
    toy, candidates = frozen
    for fc in candidates:
        raw = (object_dir(toy.paths.objects, fc.object_digest) / "candidate.json").read_bytes()
        doc = parse_candidate_any(json.loads(raw))
        assert type(doc) is CandidateManifest
        assert doc.content_digest() == fc.digest and canonical_bytes(doc) == raw
        assert doc == parse_candidate(json.loads(raw))


# Content digests of v1 documents built from fixed examples. They were computed before any v2
# model existed; a change here means a v1 document no longer serializes the way it did.
V1_GOLDEN = {
    "candidate": "sha256:cd7454407bbd41aba070839af9e1bb03c923fd1c08f4810b819e6b779cdd014b",
    "experiment": "sha256:483dc0ecde3c6e18c928c4b0b495d8ed845104a05c3bbf009583f7a044e3a62c",
    "evaluation": "sha256:db3e54523d7be21a5400b9244aa223d92ba798f99c1fa1afd701733c1073a6fb",
    "run_record": "sha256:e15be4672cd3aee9b9fdefe33a5188c8054684fe12201f00207f06e6f61be885",
    "permit": "sha256:c52416c9544fb662d6ddd2d4fd32b2ea13ebcda1e0acf852e55f0bdf6c9bfc2b",
}


@pytest.mark.parametrize("name", sorted(V1_GOLDEN))
def test_v1_document_digests_are_unchanged(name: str) -> None:
    doc = parse_document(getattr(ex, name)())
    assert doc.content_digest() == V1_GOLDEN[name]


# ----------------------------------------------------------------------------- v1 artifacts


def test_v1_artifacts_match_the_committed_digest_list() -> None:
    listed = load_v1_digests()
    # the list covers all four kinds of v1 artifact
    kinds = {
        "schema": [p for p in listed if p.startswith("contracts/schemas/v1/")],
        "case": [p for p in listed if p.startswith("contracts/cases/") and "/history/" not in p],
        "history": [p for p in listed if "/history/" in p],
        "policy": [p for p in listed if p.startswith("contracts/policy/")],
    }
    assert len(kinds["schema"]) == 20 and len(kinds["case"]) == 36 and len(kinds["history"]) == 1
    assert sorted(Path(p).name for p in kinds["policy"]) == ["budgets.yaml", "operations.yaml"]
    # hashed here directly, not through the guard
    for rel, digest in listed.items():
        if rel in STRUCTURAL_EXCEPTIONS:  # the one documented exception, tested below
            continue
        assert _sha(ROOT / rel) == digest, f"{rel} changed since the v2 versions were added"
    assert verify_v1(ROOT).ok


def test_only_v2_files_may_be_added_next_to_v1() -> None:
    added = set(scan_v1_files(ROOT)) - set(load_v1_digests())
    allowed = {f"contracts/cases/{c}/experiment.v2.yaml" for c in CASES} | {
        f"contracts/schemas/v1/{n}.schema.json"
        for n in ("candidate.v2", "trial.v2", "contract.experiment.v2", "pipeline.spec.v1", "candidate.v3")
    }
    # (V15, ADR-0086) the _demo contracts (new files) and the schemas of the versions that take them
    allowed |= {
        str(p.relative_to(ROOT))
        for c in CASES
        for p in (ROOT / "contracts" / "cases" / f"{c}_demo").rglob("*")
        if p.is_file()
    }
    allowed |= {
        f"contracts/schemas/v1/contract.{n}.schema.json"
        for n in (
            "business.v2",
            "data.v2",
            "evaluation.v2",
            "deployment.v2",
            "autonomy.v2",
            "experiment.v3",
            "experiment.v4",
        )
    }
    assert added <= allowed, sorted(added - allowed)


def test_v1_schemas_are_byte_identical_to_the_models_export() -> None:
    listed = {p: d for p, d in load_v1_digests().items() if p.startswith("contracts/schemas/v1/")}
    with tempfile.TemporaryDirectory() as tmp:
        exported = {p.name: p for p in export_schemas(Path(tmp)).values()}
        for rel, digest in listed.items():
            name = Path(rel).name
            assert name in exported, f"{name} is no longer exported"
            assert exported[name].read_bytes() == (ROOT / rel).read_bytes()
            if rel not in STRUCTURAL_EXCEPTIONS:
                assert _sha(exported[name]) == digest


def test_v1_contract_files_still_parse_as_v1() -> None:
    for case in CASES:
        doc = load_document(ROOT / f"contracts/cases/{case}/experiment.yaml", expect=ExperimentContract)
        assert isinstance(doc, ExperimentContract)
        assert doc.schema_version == "factory.contract.experiment/v1"
    history = load_document(ROOT / "contracts/cases/anomaly/history/evaluation.v1.yaml")
    assert isinstance(history, EvaluationContract)
    assert history.schema_version == "factory.contract.evaluation/v1"


def test_the_guard_reports_changed_missing_and_added_files(tmp_path: Path) -> None:
    listed = load_v1_digests()
    for rel in listed:
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, dst)
    assert verify_v1(tmp_path).ok

    target = tmp_path / "contracts/cases/fraud/experiment.yaml"
    target.write_text(target.read_text() + "# edited\n")
    gone = tmp_path / "contracts/policy/budgets.yaml"
    gone.unlink()
    extra = tmp_path / "contracts/cases/fraud/experiment.v2.yaml"
    extra.write_text("schema_version: factory.contract.experiment/v2\n")
    report = verify_v1(tmp_path)
    assert not report.ok
    assert report.changed == ("contracts/cases/fraud/experiment.yaml",)
    assert report.missing == ("contracts/policy/budgets.yaml",)
    assert report.added == ("contracts/cases/fraud/experiment.v2.yaml",)
    # only an added file: still fine (a v2 file next to v1 does not touch v1)
    target.write_bytes((ROOT / "contracts/cases/fraud/experiment.yaml").read_bytes())
    shutil.copyfile(ROOT / "contracts/policy/budgets.yaml", gone)
    assert verify_v1(tmp_path).ok


def test_the_digest_list_is_well_formed() -> None:
    doc = json.loads(DIGESTS_FILE.read_text(encoding="utf-8"))
    assert doc["schema_version"] == "factory.v1-digests/1"
    assert all(d.startswith("sha256:") and len(d) == 71 for d in doc["files"].values())
    assert list(doc["files"]) == sorted(doc["files"])


# ----------------------------------------------------------------------------- the one exception


def test_the_only_structural_exception_is_the_task_schema() -> None:
    assert set(STRUCTURAL_EXCEPTIONS) == {TASK_SCHEMA}
    doc = json.loads(DIGESTS_FILE.read_text(encoding="utf-8"))
    assert set(doc["exceptions"]) == {TASK_SCHEMA}
    assert "milestone enum" in doc["exceptions"][TASK_SCHEMA]
    # the listed digest is the pre-widening form (M0..M5), so the file is *not* byte-identical today
    assert _sha(ROOT / TASK_SCHEMA) != load_v1_digests()[TASK_SCHEMA]


def _copy_listed(tmp_path: Path) -> Path:
    for rel in load_v1_digests():
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, dst)
    return tmp_path


def _task_schema(root: Path) -> tuple[Path, dict[str, Any]]:
    path = root / TASK_SCHEMA
    return path, json.loads(path.read_text(encoding="utf-8"))


def _write_schema(path: Path, doc: dict[str, Any]) -> None:
    path.write_text(json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def test_the_task_schema_exception_is_verified_structurally(tmp_path: Path) -> None:
    root = _copy_listed(tmp_path)
    path, doc = _task_schema(root)
    enum = doc["properties"]["milestone"]["enum"]
    assert enum == [f"M{i}" for i in range(len(enum))]
    assert verify_v1(root).ok  # the widened enum with the rest of the schema as listed

    # the enum put back to the listed M0..M5 is no longer the accepted form
    old = copy.deepcopy(doc)
    old["properties"]["milestone"]["enum"] = [f"M{i}" for i in range(6)]
    _write_schema(path, old)
    assert verify_v1(root).changed == (TASK_SCHEMA,)

    # a wider or narrower or reordered enum is rejected
    for enum in (
        [f"M{i}" for i in range(14)],
        [f"M{i}" for i in range(10)],
        list(reversed(doc["properties"]["milestone"]["enum"])),
    ):
        bad = copy.deepcopy(doc)
        bad["properties"]["milestone"]["enum"] = enum
        _write_schema(path, bad)
        assert verify_v1(root).changed == (TASK_SCHEMA,), enum

    # any other change is rejected even with the right enum
    mutations: list[Callable[[dict[str, Any]], Any]] = [
        lambda d: d["properties"].pop("notes"),
        lambda d: d["properties"]["id"].update({"title": "Other"}),
        lambda d: d.update({"additionalProperties": True}),
        lambda d: d["required"].remove("id"),
    ]
    for mutate in mutations:
        bad = copy.deepcopy(doc)
        mutate(bad)
        _write_schema(path, bad)
        assert verify_v1(root).changed == (TASK_SCHEMA,)

    path.write_text("not json")
    assert verify_v1(root).changed == (TASK_SCHEMA,)
    path.unlink()
    assert verify_v1(root).missing == (TASK_SCHEMA,)
    _write_schema(path, doc)
    assert verify_v1(root).ok
