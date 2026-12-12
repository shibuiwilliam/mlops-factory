"""V15: contracts for the `<case>_demo` ids as new versions, next to v1 which stays as it is (ADR-0086).

V15-S1: each new contract (`contracts/cases/<case>_demo/*.yaml`) has the values of the old contract
(`contracts/cases/<case>/*.yaml`) and differs only in its schema version and its case ids; the old files, the
v1 schemas, the v1 digest list and the v1 enumeration (`CaseId`, `CASES`) are unchanged; the new ids are
accepted by the new versions only and hostile ids by none.

V15-S2: documents with the new ids parse; candidates, ledger rows and lineage documents written with the old
ids still read, and are mapped to the new case at read time (nothing is rewritten). An old id as new input is
refused with a hint naming the new id once the naming is flipped (V16); until then nothing changes.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, get_args

import pytest
import yaml

from mlops_factory import caseids
from mlops_factory.canonical import digest_file
from mlops_factory.contracts import demo_contracts as dc
from mlops_factory.contracts.base import CASES, CaseId
from mlops_factory.contracts.contracts import (
    AutonomyContract,
    BusinessContract,
    DataContract,
    DeploymentContract,
    EvaluationContract,
    ExperimentContract,
    ExperimentContractV2,
)
from mlops_factory.contracts.experiment_diff import diff_experiment, tuning_problems
from mlops_factory.contracts.registry import (
    DocumentError,
    export_schemas,
    load_document,
    parse_candidate,
    parse_candidate_any,
    parse_document,
    parse_experiment_contract,
)
from mlops_factory.contracts.v1_guard import load_v1_digests, verify_v1
from mlops_factory.control.ledger import Ledger
from mlops_factory.lineage.docs import DocStore
from mlops_factory.lineage.graph import graph_from_documents
from mlops_factory.testing import examples as ex

ROOT = Path(__file__).resolve().parents[2]
DEMO_ROOT = ROOT  # where the new contract files and schemas are read from
BASE_COMMIT = "737be87dfa37be41af2e373359e7a2042d8c9931"  # V14 done: the last commit before V15

OLD = ("anomaly", "fraud", "forecast", "recommendation", "vision", "nlp")
NEW = tuple(f"{c}_demo" for c in OLD)
# file -> (kind in the registry tables, the version of the old file, the version of the new file)
FILES: dict[str, tuple[str, str, str]] = {
    "business.yaml": ("business", "v1", "v2"),
    "data.yaml": ("data", "v1", "v2"),
    "evaluation.yaml": ("evaluation", "v1", "v2"),
    "deployment.yaml": ("deployment", "v1", "v2"),
    "autonomy.yaml": ("autonomy", "v1", "v2"),
    "experiment.yaml": ("experiment", "v1", "v3"),
    "experiment.v2.yaml": ("experiment", "v2", "v4"),
    "history/evaluation.v1.yaml": ("evaluation", "v1", "v2"),
}
NEW_VERSIONS = {
    "factory.contract.business/v2": "contract.business.v2.schema.json",
    "factory.contract.data/v2": "contract.data.v2.schema.json",
    "factory.contract.evaluation/v2": "contract.evaluation.v2.schema.json",
    "factory.contract.deployment/v2": "contract.deployment.v2.schema.json",
    "factory.contract.autonomy/v2": "contract.autonomy.v2.schema.json",
    "factory.contract.experiment/v3": "contract.experiment.v3.schema.json",
    "factory.contract.experiment/v4": "contract.experiment.v4.schema.json",
}
# the old version of each new one, and the model of each
OLD_MODEL = {
    "factory.contract.business/v2": BusinessContract,
    "factory.contract.data/v2": DataContract,
    "factory.contract.evaluation/v2": EvaluationContract,
    "factory.contract.deployment/v2": DeploymentContract,
    "factory.contract.autonomy/v2": AutonomyContract,
    "factory.contract.experiment/v3": ExperimentContract,
    "factory.contract.experiment/v4": ExperimentContractV2,
}
NEW_MODEL = {
    "factory.contract.business/v2": dc.BusinessContractV2,
    "factory.contract.data/v2": dc.DataContractV2,
    "factory.contract.evaluation/v2": dc.EvaluationContractV2,
    "factory.contract.deployment/v2": dc.DeploymentContractV2,
    "factory.contract.autonomy/v2": dc.AutonomyContractV2,
    "factory.contract.experiment/v3": dc.ExperimentContractV3,
    "factory.contract.experiment/v4": dc.ExperimentContractV4,
}

HOSTILE_IDS: list[Any] = [
    "anomaly_demo_demo",
    "fraud_demo_demo",
    "Anomaly_demo",
    "ANOMALY_DEMO",
    "anomaly_DEMO",
    "Fraud_Demo",
    " anomaly_demo",
    "anomaly_demo ",
    "anomaly_demo\n",
    "anomaly-demo",
    "anomaly/demo",
    "anomaly_demo/",
    "/anomaly_demo",
    "../anomaly_demo",
    "anomaly_demo/../fraud_demo",
    "anomaly_demo\\fraud_demo",
    "anomaly_demo\x00",
    "anomaly_demo,fraud_demo",
    "ａｎｏｍａｌｙ＿ｄｅｍｏ",  # full-width letters
    "anomaly_dеmo",  # a Cyrillic "е"
    "anomaly_demo​",  # zero width space
    "",
    "_demo",
    "demo",
    "all",
    "churn_demo",  # a case the factory does not have
    "toy_case",
    None,
    0,
    1.5,
    b"anomaly_demo",
    ["anomaly_demo"],
    {"anomaly_demo"},
]


def _yaml(path: Path) -> Any:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def leaf_diff(a: Any, b: Any, path: str = "$") -> dict[str, tuple[Any, Any]]:
    """Every path at which two parsed documents differ, with both values (a missing side is `<absent>`)."""
    if isinstance(a, dict) and isinstance(b, dict):
        out: dict[str, tuple[Any, Any]] = {}
        for k in sorted(a.keys() | b.keys(), key=str):
            out |= leaf_diff(a.get(k, "<absent>"), b.get(k, "<absent>"), f"{path}.{k}")
        return out
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        out = {}
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            out |= leaf_diff(x, y, f"{path}[{i}]")
        return out
    return {} if a == b and type(a) is type(b) else {path: (a, b)}


def _all_pairs() -> list[tuple[str, str, str]]:
    """(old case, file, new case) of every contract file that exists for the old case."""
    return [(o, f, f"{o}_demo") for o in OLD for f in FILES if (ROOT / "contracts/cases" / o / f).is_file()]


def _git(*args: str) -> bytes:
    git = shutil.which("git")
    assert git is not None, "git is needed to compare with the base commit (no skip)"
    done = subprocess.run([git, *args], cwd=ROOT, capture_output=True, check=False, timeout=120)
    assert done.returncode == 0, done.stderr.decode()[-500:]
    return done.stdout


# =============================================================================================== V15-S1


def test_the_pairs_cover_every_old_contract_file() -> None:
    pairs = _all_pairs()
    assert len(pairs) == 6 * 7 + 1  # seven files per case, and anomaly's history of its evaluation contract
    on_disk = {
        p.relative_to(ROOT / "contracts/cases").as_posix()
        for case in OLD
        for p in (ROOT / "contracts/cases" / case).rglob("*.yaml")
    }
    assert on_disk == {f"{o}/{f}" for o, f, _ in pairs}, (
        "a contract file of an old case has no new counterpart"
    )


@pytest.mark.parametrize(("old", "file", "new"), _all_pairs())
def test_s1_the_new_contract_differs_from_the_old_only_in_version_and_case_ids(
    old: str, file: str, new: str
) -> None:
    kind, v_old, v_new = FILES[file]
    a = _yaml(ROOT / "contracts/cases" / old / file)
    b = _yaml(DEMO_ROOT / "contracts/cases" / new / file)
    diff = leaf_diff(a, b)
    expected = {
        "$.schema_version": (f"factory.contract.{kind}/{v_old}", f"factory.contract.{kind}/{v_new}"),
        "$.case": (old, new),
    }
    if kind == "autonomy":
        for i, grant in enumerate(a["standing_grants"]):
            for j, _case in enumerate(grant["scope"].get("cases", [])):
                expected[f"$.standing_grants[{i}].scope.cases[{j}]"] = (old, new)
        assert len([k for k in expected if ".scope.cases[" in k]) == 2  # both grants name the case
    assert diff == expected, (
        {k: v for k, v in diff.items() if k not in expected},
        {k: v for k, v in expected.items() if k not in diff},
    )


def test_the_value_comparison_sees_a_changed_threshold_or_limit() -> None:
    """The comparison of S1 is not vacuous: a changed value, an added key, a changed id fail it."""
    a = _yaml(ROOT / "contracts/cases/fraud/evaluation.yaml")
    for path, change in (
        (("min_improvement",), 0.5),
        (("absolute_floor",), 0.0),
        (("max_candidates_per_holdout",), 11),
        (("ci", "level"), 0.9),
        (("primary_metric", "name"), "accuracy"),
    ):
        b = copy.deepcopy(a)
        target = b
        for part in path[:-1]:
            target = target[part]
        assert target.get(path[-1]) != change
        target[path[-1]] = change
        assert list(leaf_diff(a, b)) == ["$." + ".".join(path)]
    b = copy.deepcopy(a)
    b["extra"] = 1
    assert list(leaf_diff(a, b)) == ["$.extra"]
    assert leaf_diff(a, copy.deepcopy(a)) == {}


@pytest.mark.parametrize(("old", "file", "new"), _all_pairs())
def test_s1_the_parsed_models_hold_the_same_values(old: str, file: str, new: str) -> None:
    a = load_document(ROOT / "contracts/cases" / old / file)
    b = load_document(DEMO_ROOT / "contracts/cases" / new / file)
    assert isinstance(b, type(a))  # a new version has the fields and the rules of the old one
    da, db = a.model_dump(mode="json"), b.model_dump(mode="json")
    for doc, case in ((da, old), (db, new)):
        assert doc.pop("case") == case
        doc.pop("schema_version")
        for grant in doc.get("standing_grants", []):
            assert grant["scope"]["cases"] == ([case] if grant["scope"]["cases"] else [])
            grant["scope"]["cases"] = []
    assert da == db


def test_s1_the_evaluation_criteria_are_the_old_values() -> None:
    """The values that decide an acceptance, read from the two files: thresholds, margins, caps, slices."""
    for old in OLD:
        a = load_document(ROOT / "contracts/cases" / old / "evaluation.yaml")
        b = load_document(DEMO_ROOT / "contracts/cases" / f"{old}_demo/evaluation.yaml")
        assert isinstance(a, EvaluationContract) and isinstance(b, dc.EvaluationContractV2)
        for field in (
            "version",
            "primary_metric",
            "secondary_metrics",
            "min_improvement",
            "non_inferiority_margin",
            "absolute_floor",
            "slices",
            "min_samples",
            "ci",
            "max_candidates_per_request",
            "max_candidates_per_holdout",
            "missing_evidence",
            "acceptance_split",
            "owner",
        ):
            assert getattr(a, field) == getattr(b, field), (old, field)
        assert b.max_candidates_per_holdout <= 10 and b.max_candidates_per_request <= 2
    # the budgets and the forbidden features, from the experiment and data contracts
    for old in OLD:
        for file in ("experiment.yaml", "experiment.v2.yaml"):
            a = load_document(ROOT / "contracts/cases" / old / file)
            b = load_document(DEMO_ROOT / "contracts/cases" / f"{old}_demo" / file)
            assert isinstance(a, ExperimentContract | ExperimentContractV2)
            assert isinstance(b, dc.ExperimentContractV3 | dc.ExperimentContractV4)
            assert (
                a.budgets == b.budgets and a.seeds == b.seeds and a.forbidden_changes == b.forbidden_changes
            )
        a = load_document(ROOT / "contracts/cases" / old / "data.yaml")
        b = load_document(DEMO_ROOT / "contracts/cases" / f"{old}_demo/data.yaml")
        assert isinstance(a, DataContract) and isinstance(b, dc.DataContractV2)
        assert a.forbidden_features == b.forbidden_features and a.split == b.split
        assert a.forbidden_features, old  # the check is not about empty lists


def test_s1_every_new_directory_is_a_demo_case_and_holds_exactly_the_old_files() -> None:
    dirs = sorted(p.name for p in (DEMO_ROOT / "contracts/cases").iterdir() if p.is_dir())
    assert dirs == sorted((*OLD, *NEW))
    for old in OLD:
        old_files = {
            p.relative_to(ROOT / "contracts/cases" / old).as_posix()
            for p in (ROOT / "contracts/cases" / old).rglob("*")
            if p.is_file()
        }
        new_dir = DEMO_ROOT / "contracts/cases" / f"{old}_demo"
        new_files = {p.relative_to(new_dir).as_posix() for p in new_dir.rglob("*") if p.is_file()}
        assert new_files == old_files, old


PINS = "contracts/pins/accepted-changes.yaml"
# the code this version edits on purpose; each is recorded in the table of accepted changes (below)
EDITED_ON_PURPOSE = {
    "src/mlops_factory/contracts/registry.py",  # LAZY_MODELS: the seven new versions (V15); the readers (V16)
    "src/mlops_factory/contracts/experiment_diff.py",  # per-case rules read through the old name
    PINS,
    # V16 (the switch, ADR-0086): the records of any time take either naming (`RecordCaseId`: the exported
    # JSON Schemas stay as they were, below), a workflow id may hold `_` (a case id does), the built-in case
    # table lists the new ids, and the pipeline spec and manifests take the record type
    "src/mlops_factory/contracts/base.py",
    "src/mlops_factory/contracts/manifests.py",
    "src/mlops_factory/contracts/pipeline_spec.py",
    "src/mlops_factory/contracts/payload_base.py",
    "src/mlops_factory/contracts/case_descriptors.py",
}


def test_s1_the_old_files_and_the_v1_pins_equal_the_base_commit() -> None:
    names = (
        _git("ls-tree", "-r", "--name-only", BASE_COMMIT, "--", "contracts", "src/mlops_factory/contracts")
        .decode()
        .split()
    )
    assert len(names) > 80
    assert (
        "contracts/cases/fraud/evaluation.yaml" in names
        and "contracts/schemas/v1/candidate.v1.schema.json" in names
    )
    assert "src/mlops_factory/contracts/v1_digests.json" in names and "contracts/policy/budgets.yaml" in names
    changed = []
    for name in names:
        if not (ROOT / name).is_file():
            changed.append(f"{name} (removed)")
            continue
        base = hashlib.sha256(_git("show", f"{BASE_COMMIT}:{name}")).hexdigest()
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != base:
            changed.append(name)
    assert sorted(set(changed) - EDITED_ON_PURPOSE) == [], "an old contract, schema, pin or model changed"
    # contracts.py (the v1 contract models, pinned by the stage caches and the guards) is as it was;
    # base.py and manifests.py changed in V16 only to take both namings in records (their exported schemas
    # did not move: every `contracts/schemas/v1/*.schema.json` is in `names` above and equals the base commit)
    assert "src/mlops_factory/contracts/contracts.py" not in changed
    assert [
        n for n in changed if n.startswith("contracts/") and n != PINS
    ] == []  # no v1 file, schema or policy moved


def test_s1_the_accepted_changes_table_keeps_every_entry_of_v15_under_its_path_or_its_renamed_path() -> None:
    """V16 renamed `cases/<case>` to `cases/<case>_demo` and changed the registry again: an entry of the table
    of V15 is still there (at its path or at the renamed path) with the digest of today's bytes."""
    now = {e["path"]: e for e in yaml.safe_load((DEMO_ROOT / PINS).read_text(encoding="utf-8"))["changes"]}
    base = {e["path"]: e for e in yaml.safe_load(_git("show", f"{BASE_COMMIT}:{PINS}").decode())["changes"]}
    assert base
    for path in base:
        renamed = re.sub(
            r"/cases/(anomaly|fraud|forecast|recommendation|vision|nlp)/", r"/cases/\1_demo/", path
        )
        assert renamed in now, path
        assert now[renamed]["sha256"] == hashlib.sha256((ROOT / renamed).read_bytes()).hexdigest(), renamed
    registry = "src/mlops_factory/contracts/registry.py"
    assert now[registry]["sha256"] == hashlib.sha256((ROOT / registry).read_bytes()).hexdigest()


def test_s1_the_v1_digest_list_still_verifies_and_lists_no_new_file() -> None:
    report = verify_v1(ROOT)
    assert report.ok and report.changed == () and report.missing == ()
    listed = load_v1_digests()
    assert not [p for p in listed if "_demo/" in p or p.endswith(tuple(NEW_VERSIONS.values()))]
    for old in OLD:  # the old files are listed and have exactly the digest
        for file in FILES:
            rel = f"contracts/cases/{old}/{file}"
            if (ROOT / rel).is_file() and file != "experiment.v2.yaml":  # that one was added after the list
                assert listed[rel] == digest_file(ROOT / rel), rel
    # a new file is reported as added, never as a change of v1
    assert set(verify_v1(DEMO_ROOT).added) >= {
        f"contracts/cases/{n}/{f}"
        for n in NEW
        for f in FILES
        if (DEMO_ROOT / f"contracts/cases/{n}/{f}").is_file()
    }


def test_s1_the_v1_enumeration_is_unchanged_and_still_equals_the_active_ids() -> None:
    assert get_args(CaseId) == OLD
    assert CASES == OLD
    assert caseids.ACTIVE_NAMING == "demo"  # V16 flipped it, with the pieces named in caseids.py
    assert tuple(CASES) == caseids.active_case_ids(naming="legacy")  # the v1 enumeration is the old naming
    assert caseids.active_case_ids() == dc.DEMO_CASES  # the ids in use are the demo versions' ids
    for model in OLD_MODEL.values():
        assert "case" in model.model_fields


def test_s1_the_demo_ids_are_the_ones_of_the_one_table() -> None:
    assert dc.DEMO_CASES == NEW == caseids.active_case_ids(naming="demo")
    assert (*OLD, *NEW) == dc.ANY_CASES
    assert frozenset(dc.ANY_CASES) == caseids.all_known_names()
    for model in NEW_MODEL.values():
        if "case" in model.model_fields:
            assert get_args(model.model_fields["case"].annotation) == NEW
    assert get_args(dc.AnyCaseId) == dc.ANY_CASES
    assert set(dc.DEMO_CONTRACT_MODELS.values()) == set(NEW_MODEL.values())


def test_s1_every_new_version_is_registered_next_to_v1_and_none_is_a_v1_version() -> None:
    for version, model in NEW_MODEL.items():
        schema_version = get_args(model.model_fields["schema_version"].annotation)
        assert schema_version == (version,)
        assert version not in {
            get_args(m.model_fields["schema_version"].annotation)[0] for m in OLD_MODEL.values()
        }
    # the old versions still dispatch to the old models
    for version, old_model in (
        ("factory.contract.business/v1", BusinessContract),
        ("factory.contract.evaluation/v1", EvaluationContract),
        ("factory.contract.experiment/v1", ExperimentContract),
        ("factory.contract.experiment/v2", ExperimentContractV2),
        ("factory.contract.autonomy/v1", AutonomyContract),
    ):
        from mlops_factory.contracts.registry import model_for

        assert model_for(version) is old_model


# ----- the new ids are accepted by the new versions only


def _doc_of(case_dir: str, file: str) -> dict[str, Any]:
    return _yaml(DEMO_ROOT / "contracts/cases" / case_dir / file)


@pytest.mark.parametrize(("old", "file", "new"), _all_pairs())
def test_s1_a_demo_id_is_refused_by_the_old_version_and_an_old_id_by_the_new_one(
    old: str, file: str, new: str
) -> None:
    new_doc = _doc_of(new, file)
    old_doc = _doc_of(old, file)
    parse_document(new_doc)
    parse_document(old_doc)
    # a document of the new version with the old id: refused, and the hint names the new id
    with pytest.raises(DocumentError) as err:
        parse_document({**new_doc, "case": old})
    assert "case" in str(err.value) and repr(new) in str(err.value)
    # a document of the old version with the new id: refused by the closed enumeration of v1
    with pytest.raises(DocumentError, match="case"):
        parse_document({**old_doc, "case": new})
    # the version decides the model: swapping only the schema_version fails (the id is of the other set)
    with pytest.raises(DocumentError):
        parse_document({**new_doc, "schema_version": old_doc["schema_version"]})
    with pytest.raises(DocumentError):
        parse_document({**old_doc, "schema_version": new_doc["schema_version"]})


@pytest.mark.parametrize("hostile", HOSTILE_IDS, ids=repr)
def test_s1_hostile_ids_are_refused_by_every_new_version(hostile: Any) -> None:
    for version in NEW_VERSIONS:
        file = next(f for f, (k, _, v) in FILES.items() if version == f"factory.contract.{k}/{v}")
        doc = _doc_of("fraud_demo", file)
        assert parse_document(doc).content_digest()  # the document is valid before the change
        with pytest.raises(DocumentError):
            parse_document({**doc, "case": hostile})
    # and in the scope of a grant of the autonomy contract
    doc = _doc_of("fraud_demo", "autonomy.yaml")
    bad = copy.deepcopy(doc)
    bad["standing_grants"][0]["scope"]["cases"] = [hostile]
    with pytest.raises(DocumentError):
        parse_document(bad)


def test_s1_an_old_id_in_a_grant_scope_is_refused_with_the_new_id() -> None:
    bad = _doc_of("fraud_demo", "autonomy.yaml")
    bad["standing_grants"][0]["scope"]["cases"] = ["fraud"]
    with pytest.raises(DocumentError, match="fraud_demo"):
        parse_document(bad)
    mixed = _doc_of("fraud_demo", "autonomy.yaml")
    mixed["standing_grants"][0]["scope"]["cases"] = ["fraud_demo", "nlp"]
    with pytest.raises(DocumentError, match="nlp_demo"):
        parse_document(mixed)
    other = _doc_of("fraud_demo", "autonomy.yaml")  # another case's demo id is a valid scope value
    other["standing_grants"][0]["scope"]["cases"] = ["fraud_demo", "nlp_demo"]
    assert parse_document(other)


def test_s1_the_readers_of_the_old_models_read_the_demo_version_of_the_same_contract_only() -> None:
    """V16: `expect=EvaluationContract` means "the evaluation contract of a case", whatever its id's naming;
    the experiment reader reads the four versions; another contract is still refused."""
    v3 = _doc_of("fraud_demo", "experiment.yaml")
    v4 = _doc_of("fraud_demo", "experiment.v2.yaml")
    assert isinstance(parse_experiment_contract(v3), dc.ExperimentContractV3)
    assert isinstance(parse_experiment_contract(v4), dc.ExperimentContractV4)
    assert isinstance(parse_experiment_contract(_doc_of("fraud", "experiment.yaml")), ExperimentContract)
    # a reader that names its model reads that contract in either naming, and no other document
    for file, expect in (("evaluation.yaml", EvaluationContract), ("business.yaml", BusinessContract)):
        assert isinstance(
            load_document(DEMO_ROOT / "contracts/cases/fraud_demo" / file, expect=expect), expect
        )
        assert isinstance(load_document(ROOT / "contracts/cases/fraud" / file, expect=expect), expect)
        other = BusinessContract if expect is EvaluationContract else EvaluationContract
        with pytest.raises(DocumentError, match="expected"):
            load_document(DEMO_ROOT / "contracts/cases/fraud_demo" / file, expect=other)
    with pytest.raises(DocumentError, match="expected"):  # experiment v3 is not experiment v2's successor
        load_document(DEMO_ROOT / "contracts/cases/fraud_demo/experiment.yaml", expect=ExperimentContractV2)
    doc = load_document(
        DEMO_ROOT / "contracts/cases/fraud_demo/evaluation.yaml", expect=dc.EvaluationContractV2
    )
    assert isinstance(doc, dc.EvaluationContractV2)


def test_s1_a_value_cannot_be_smuggled_through_the_inherited_rules() -> None:
    """The new versions keep every rule of the old ones (they are not looser)."""
    ev = _doc_of("fraud_demo", "evaluation.yaml")
    for change in (
        {"max_candidates_per_holdout": 11},
        {"max_candidates_per_request": 3},
        {"missing_evidence": "pass"},
    ):
        with pytest.raises(DocumentError):
            parse_document({**ev, **change})
    with pytest.raises(DocumentError):
        parse_document({**ev, "unknown_field": 1})
    data = _doc_of("fraud_demo", "data.yaml")
    with pytest.raises(DocumentError, match="label column"):
        parse_document({**data, "label": {**data["label"], "column": "no_such_column"}})
    ex4 = _doc_of("anomaly_demo", "experiment.v2.yaml")
    ex4["tuning"]["pruner"] = "median"
    with pytest.raises(DocumentError, match="anomaly_demo"):
        parse_document(ex4)  # only the iterative case may use a pruner
    vis = _doc_of("vision_demo", "experiment.v2.yaml")
    vis["tuning"]["pruner"] = "median"
    assert parse_document(vis)
    nobase = _doc_of("fraud_demo", "experiment.yaml")
    nobase["models"] = [{**m, "role": "comparison"} for m in nobase["models"]]
    with pytest.raises(DocumentError, match="baseline"):
        parse_document(nobase)


def test_s1_the_tuning_checks_and_the_diff_apply_to_the_demo_cases() -> None:
    for old in OLD:
        new = f"{old}_demo"
        ev = parse_document(_doc_of(new, "evaluation.yaml"))
        v3 = parse_document(_doc_of(new, "experiment.yaml"))
        v4 = parse_document(_doc_of(new, "experiment.v2.yaml"))
        assert isinstance(ev, dc.EvaluationContractV2) and isinstance(v4, dc.ExperimentContractV4)
        assert tuning_problems(v4, ev) == [], new
        assert diff_experiment(v3, v4, ev).violations == (), new
        # the same objects of the old case give the same answer (the rules are those of the old name)
        old_ev = parse_document(_doc_of(old, "evaluation.yaml"))
        old_v4 = parse_document(_doc_of(old, "experiment.v2.yaml"))
        assert isinstance(old_v4, ExperimentContractV2) and isinstance(old_ev, EvaluationContract)
        assert tuning_problems(old_v4, old_ev) == []
        # an evaluation contract of another case is still a problem
        other = parse_document(_doc_of("nlp_demo" if new != "nlp_demo" else "fraud_demo", "evaluation.yaml"))
        assert isinstance(other, dc.EvaluationContractV2)
        assert any("evaluation contract is for case" in p for p in tuning_problems(v4, other))


def test_s1_the_diff_still_refuses_what_the_old_diff_refuses_under_a_demo_name() -> None:
    v3 = parse_document(_doc_of("anomaly_demo", "experiment.yaml"))
    raw = _doc_of("anomaly_demo", "experiment.v2.yaml")
    booster = {
        "id": "xgboost",
        "family": "gradient_boosting_xgb",
        "role": "comparison",
        "loader": "xgboost_ubj",
    }
    raw["models"] = [*raw["models"], booster]  # only fraud and forecast may add a booster
    v4 = parse_document(raw)
    assert any("model_case" in v for v in diff_experiment(v3, v4).violations)
    # and the same document under the old name is refused the same way
    old3 = parse_document(_doc_of("anomaly", "experiment.yaml"))
    old_raw = _doc_of("anomaly", "experiment.v2.yaml")
    old_raw["models"] = [*old_raw["models"], booster]
    assert any("model_case" in v for v in diff_experiment(old3, parse_document(old_raw)).violations)
    # fraud may (a booster from the allowlist), and that holds under the demo name
    f3 = parse_document(_doc_of("fraud_demo", "experiment.yaml"))
    f_raw = _doc_of("fraud_demo", "experiment.v2.yaml")
    assert any(m["id"] == "xgboost" for m in f_raw["models"])
    assert diff_experiment(f3, parse_document(f_raw)).violations == ()


# ----- the schemas


def test_s1_the_new_schemas_are_the_models_and_the_old_schemas_are_untouched() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        written = export_schemas(Path(tmp))
        for version, name in NEW_VERSIONS.items():
            fresh = written[version].read_text(encoding="utf-8")
            committed = (DEMO_ROOT / "contracts/schemas/v1" / name).read_text(encoding="utf-8")
            assert committed == fresh, name
            schema = json.loads(fresh)
            assert schema["properties"]["schema_version"]["const"] == version
            assert schema["additionalProperties"] is False
            assert schema["properties"]["case"]["enum"] == list(NEW)
        # every other schema equals the committed one, so no old schema changed
        for version, path in written.items():
            if version not in NEW_VERSIONS:
                assert (ROOT / "contracts/schemas/v1" / path.name).read_text(
                    encoding="utf-8"
                ) == path.read_text(encoding="utf-8")


# =============================================================================================== V15-S2


def test_s2_every_new_contract_file_parses_with_its_own_case_id() -> None:
    n = 0
    for old, file, new in _all_pairs():
        doc = load_document(DEMO_ROOT / "contracts/cases" / new / file)
        assert type(doc) in NEW_MODEL.values()
        assert doc.model_dump()["case"] == new
        assert dc.record_case(doc.model_dump()["case"]) == new == dc.record_case(old)
        n += 1
    assert n == 43


def test_s2_the_new_contract_digests_differ_from_the_old_ones() -> None:
    """A new contract is a new document: it has its own digest (the version and the id are inside)."""
    for old, file, new in _all_pairs():
        a = load_document(ROOT / "contracts/cases" / old / file)
        b = load_document(DEMO_ROOT / "contracts/cases" / new / file)
        assert a.content_digest() != b.content_digest()


def _candidate(case: str) -> dict[str, Any]:
    return {**ex.candidate(), "case": case}


def test_s2_old_candidates_read_and_map_to_the_new_case() -> None:
    for old in OLD:
        doc = parse_candidate(_candidate(old))  # a record written before the switch reads as it was
        assert doc.case == old
        assert dc.record_case(doc.case) == f"{old}_demo"
        assert caseids.holdout_case(doc.case) == old
        assert (
            parse_candidate(_candidate(f"{old}_demo")).case == f"{old}_demo"
        )  # a record written since (V16)
        with pytest.raises(DocumentError, match="case"):
            parse_candidate(_candidate(f"{old}_extra"))  # no other id
    v1 = _candidate("fraud")
    assert (
        parse_candidate_any(v1).content_digest() == parse_candidate(v1).content_digest()
    )  # reading changes nothing


def test_s2_a_candidate_v3_takes_the_demo_id_and_the_old_id() -> None:
    base = {
        **ex.candidate(),
        "schema_version": "factory.candidate/v3",
        "artifacts": [{"path": "model.ubj", "digest": "sha256:" + "3" * 64, "loader": "xgboost_ubj"}],
        "inference_backend": {
            "kind": "xgboost",
            "library": "xgboost",
            "version": "3.4.1",
            "format": "ubjson",
        },
        "pipeline": {
            "engine": "temporal",
            "workflow_id": "wf-1",
            "stage_cache_keys": {"train": "sha256:" + "1" * 64, "predict_dev": "sha256:" + "2" * 64},
            "code_digest": "sha256:" + "3" * 64,
        },
        "execution": {"kind": "local", "os": "darwin", "arch": "arm64"},
        "plugins": [],
    }
    del base["dvc_lock"]
    for case in ("fraud_demo", "fraud"):
        doc = parse_candidate_any({**base, "case": case})
        assert doc.case == case
        assert dc.record_case(doc.case) == "fraud_demo"
    # v3 takes an open id (V08): the shape and the reserved names are its limits, not the six names. So a
    # name like `fraud_demo_demo` is a valid open id for it; only the contracts' versions are closed.
    # (The shared model strips surrounding whitespace of a plain string, so v3 reads `fraud_demo\n` as
    # `fraud_demo`; the Literal of the contracts does not.)
    for hostile in ("Fraud_demo", "fraud demo", "fraud-demo", "html", "../fraud_demo", ""):
        with pytest.raises(DocumentError):
            parse_candidate_any({**base, "case": hostile})


def test_s2_old_ledger_rows_read_and_map_to_the_new_case(tmp_path: Path) -> None:
    with Ledger(tmp_path / "control.sqlite") as led:
        for i, old in enumerate(OLD):
            led.create_request(f"req-old-{i}", old, actor="test")
            led.put_trial(f"trial-old-{i}", f"req-old-{i}", old, {"model": "m", "seed": i}, actor="test")
        led.create_request(
            "req-new", "fraud_demo", actor="test"
        )  # a row of the new naming is stored as it is
        rows = {
            r["request_id"]: r["case_id"]
            for r in led.conn.execute("SELECT request_id, case_id FROM requests")
        }
        trials = [r["case_id"] for r in led.conn.execute("SELECT case_id FROM trials ORDER BY trial_key")]
    assert [rows[f"req-old-{i}"] for i in range(6)] == list(OLD)  # the old rows are not rewritten
    assert rows["req-new"] == "fraud_demo"
    assert sorted(trials) == sorted(OLD)
    assert [dc.record_case(c) for c in rows.values() if c != "fraud_demo"] == [f"{o}_demo" for o in OLD]
    # old and new rows of one case fall together after the mapping
    assert len({dc.record_case(c) for c in ("fraud", "fraud_demo")}) == 1


def test_s2_old_lineage_documents_read_and_map_to_the_new_case(tmp_path: Path) -> None:
    store = DocStore(tmp_path / "lineage")
    old = parse_candidate(_candidate("recommendation"))
    ev_old = load_document(ROOT / "contracts/cases/recommendation/evaluation.yaml")
    ev_new = load_document(DEMO_ROOT / "contracts/cases/recommendation_demo/evaluation.yaml")
    digests = [store.put(old), store.put(ev_old), store.put(ev_new)]
    assert len(set(digests)) == 3
    fresh = DocStore(tmp_path / "lineage")  # read back from the files, as another process would
    for digest, expect_type, expect_case in zip(
        digests,
        (type(old), EvaluationContract, dc.EvaluationContractV2),
        ("recommendation",) * 2 + ("recommendation_demo",),
        strict=True,
    ):
        doc = fresh.find(digest)
        assert doc is not None
        assert type(doc) is expect_type and doc.model_dump()["case"] == expect_case
        assert doc.content_digest() == digest
        assert dc.record_case(expect_case) == "recommendation_demo"
    docs = {d: fresh.find(d) for d in digests}
    graph = graph_from_documents({d: doc for d, doc in docs.items() if doc is not None})
    assert any("recommendation/" in n.label for n in graph.nodes.values())  # the label keeps the recorded id


def test_s2_record_case_maps_both_names_and_refuses_the_rest() -> None:
    assert [dc.record_case(c) for c in OLD] == list(NEW)
    assert [dc.record_case(c) for c in NEW] == list(NEW)
    for hostile in HOSTILE_IDS:
        if hostile in NEW:
            continue
        with pytest.raises(caseids.CaseIdError):
            dc.record_case(hostile)


def test_s2_an_old_id_as_new_input_is_refused_with_the_new_id_after_the_flip() -> None:
    # V16 flipped the naming: the old id is reserved for reading records, with a hint naming the new id
    for old, new in zip(OLD, NEW, strict=True):
        with pytest.raises(caseids.CaseIdError, match=new):
            caseids.parse_input(old)
        assert caseids.parse_input(new) == new
        # the old naming, asked for explicitly, is what it was
        assert caseids.parse_input(old, naming="legacy") == old
        with pytest.raises(caseids.CaseIdError, match="not in use yet"):
            caseids.parse_input(new, naming="legacy")
    assert caseids.ACTIVE_NAMING == "demo"


# ----- importing the registry must not load the new module (the stage processes import it)


def test_s2_importing_the_registry_does_not_load_the_demo_models_or_the_case_table() -> None:
    code = (
        "import sys\n"
        "import mlops_factory.contracts.registry as r\n"
        "assert 'mlops_factory.contracts.demo_contracts' not in sys.modules\n"
        "assert 'mlops_factory.caseids' not in sys.modules\n"
        "assert r.model_for('factory.contract.business/v2') is not None\n"
        "assert 'mlops_factory.contracts.demo_contracts' in sys.modules\n"
    )
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-1500:]
