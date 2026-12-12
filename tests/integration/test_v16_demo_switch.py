"""V16 (M20, ADR-0086): the six built-in cases are `<case>_demo` inside the code.

V16-S1  The smoke of each case runs under its new id, and an old name given as NEW input is refused with a
        hint that names the new id (at every entry point of this task's scope: the id table, the adapter
        lookup, the case registry, the evaluator's adapter lookup, the data builder).
V16-S2  The same raw data gives the same row-id sets per split as before the rename. The golden values were
        computed from the commit before V16 (old ids) on the same synthetic projects (`testing.m3`): a hash
        of the sorted row ids of each split, never the rows. Nothing derives a seed or a salt from the case
        name: the split seed is the data contract's, which the demo contract copies.

Synthetic fixture data only; no network, no real dataset, no acceptance evaluation.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

import pandas as pd
import pytest

from mlops_factory import caseids
from mlops_factory.cases import CaseNotImplemented, case_module
from mlops_factory.contracts.case_descriptors import UnknownCase, get_case
from mlops_factory.contracts.contracts import DataContract
from mlops_factory.contracts.registry import load_document
from mlops_factory.evaluation.case_adapters import CaseNotSupported, adapter_for
from mlops_factory.paths import FactoryPaths
from mlops_factory.testing import m3

REPO = Path(__file__).resolve().parents[2]
OLD = ("anomaly", "fraud", "forecast", "recommendation", "vision", "nlp")
NEW = tuple(f"{c}_demo" for c in OLD)

# {case (OLD id): {split: (rows, sha256 of the sorted row ids joined by "\n")}}, from the tree at
# 65d71a4 (the commit before V16) with `testing.m3.make_project(<old id>)`.
GOLDEN: dict[str, dict[str, tuple[int, str]]] = {
    "anomaly": {
        "train": (360, "df007bdf0e72bcd54a1ade7eb6a432048349990eb66d1be3a7b12142b0e14cdc"),
        "dev": (120, "c1d5c9c559474a7488b0c7fdee0b43649c3b0cdeca868aec80fdad06bdd7ecfa"),
        "acceptance": (120, "94b3beed9e70e7beaa596bf031563678f75fee551417faac14c93153a8a184fb"),
    },
    "fraud": {
        "train": (4100, "06e4c5f2ce60ff799ef79d305094df90ab18c566f262e52034e57d0759b01563"),
        "dev": (1272, "f7f7950425b9932ee66b8d04edfd9d65d49b85a8bfec8086ac0359f1f990673f"),
        "acceptance": (1356, "b30fdf25dc813672804d9e14d8dc01adab9d84e43c166432b3f13a531b02e953"),
    },
    "forecast": {
        "train": (1200, "56f94d05dd6f27628431ebd3a04a8aca3064449a6ec6f6d66162f1859051e56e"),
        "dev": (2952, "571c971ffc4c7fe146a57d8f36ff32e20d6e5d3ea7e78c9d22028ee77f6f0400"),
        "acceptance": (840, "e75d3aef765536c9c8bdc8e6b31347b1ce4532baf94814170a8743f527dcb214"),
    },
    "recommendation": {
        "train": (7565, "6dc129f2199d7f29284fa8edcbe49ee11ca0aea64c2fad8afc1291d07539b0e3"),
        "dev": (636, "b198e4edaa61411b2f3d88bc7617e2fe3b7b5cc69faec8800f6325e4e75e8123"),
        "acceptance": (264, "308f272e0b911e44d1bb65b3aa8d33e861c6cd0ac588186f31933e950f9e39be"),
    },
    "vision": {
        "train": (270, "4bbcab44d2e4e08fbf298c24c4666af28217fd0b7d0d4199dbb00b97c816747c"),
        "dev": (30, "bf0a7f8b4a581f6eb05ab496fc87bf13d91f5b0821f22817aab9486c7a2e4fd5"),
        "acceptance": (40, "9256e172713eb11155d448567e404cc8878d6d1ef97686008063397292e46942"),
    },
    "nlp": {
        "train": (269, "00a66949203fceabb6ce1cd8e49910ef4538e8cddeda1e3581dffd468051f842"),
        "dev": (101, "c4468150016a967d08cc989c1336557de3b33c42ce5b784f6cc15aba0136a2f7"),
        "acceptance": (82, "5bea5fd0fc0a8ebe474ef54ccbd4247c392dacdf6b127b07925a0a235c3428f4"),
    },
}


# ===================================================================================== V16-S1


@pytest.mark.parametrize("case", NEW)
def test_s1_the_smoke_of_each_case_runs_under_its_new_id(case: str, tmp_path: Path) -> None:
    assert case in m3.ALL_CASES and case in caseids.ACTIVE_CASES
    env = {**os.environ, "FACTORY_PROJECT_ROOT": str(REPO), "TMPDIR": str(tmp_path)}
    out = subprocess.run(
        m3.smoke_command(case), cwd=REPO, env=env, capture_output=True, text=True, timeout=900, check=False
    )
    assert out.returncode == 0, out.stderr[-3000:]
    report = json.loads(out.stdout[out.stdout.index("{") :])
    assert report["case"] == case, "the report names the case by its new id"
    assert set(report["models"]) == set(
        case_module(case).MODELS
    )  # the models of the case package `<case>_demo`
    for model in report["models"].values():
        assert model["candidate"].startswith("sha256:") and model["predicted"] > 0
    assert not [p for p in tmp_path.iterdir() if p.name.startswith("mlops-factory-smoke-")]  # removed


@pytest.mark.parametrize(("old", "new"), list(zip(OLD, NEW, strict=True)))
def test_s1_an_old_name_as_new_input_is_refused_naming_the_new_id(old: str, new: str, tmp_path: Path) -> None:
    with pytest.raises(caseids.CaseIdError) as table:
        caseids.parse_input(old)
    assert repr(new) in str(table.value) and repr(old) in str(table.value)
    with pytest.raises(CaseNotImplemented) as lookup:  # the adapter package lookup
        case_module(old)
    assert repr(new) in str(lookup.value)
    with pytest.raises(UnknownCase) as registry:  # the case registry
        get_case(old)
    assert repr(new) in str(registry.value)
    with pytest.raises(
        CaseNotSupported
    ) as evaluator:  # the evaluator's adapter table (no hint: its code is pinned)
        adapter_for(old)
    assert repr(old) in str(evaluator.value) and new in str(evaluator.value)  # it lists the adapters it has
    from mlops_factory.data.build import build_case

    with pytest.raises(UnknownCase) as data:  # the data builder
        build_case(tmp_path, old)
    assert repr(new) in str(data.value)
    # the new id resolves everywhere the old one is refused
    assert case_module(new).__name__ == f"mlops_factory.cases.{new}"
    assert get_case(new).id == new and adapter_for(new).case == new


def test_s1_a_name_that_is_not_a_case_gets_no_hint(tmp_path: Path) -> None:
    for name in ("toy_case", "fraud_demo_demo", "FRAUD", "fraud "):
        with pytest.raises(CaseNotImplemented) as lookup:
            case_module(name)
        assert "old name" not in str(lookup.value)
        with pytest.raises(UnknownCase) as registry:
            get_case(name)
        assert "old name" not in str(registry.value)


def test_s1_the_old_directories_and_files_are_gone_and_the_new_ones_hold_the_case() -> None:
    cases_dir = REPO / "src" / "mlops_factory" / "cases"
    pipelines = REPO / "pipelines"
    for old, new in zip(OLD, NEW, strict=True):
        assert not (cases_dir / old).exists() and (cases_dir / new / "__init__.py").is_file()
        assert not (pipelines / old).exists() and (pipelines / new / "pipeline.yaml").is_file()
        assert (REPO / "contracts" / "cases" / old / "data.yaml").is_file()  # the v1 files stay
        assert (REPO / "contracts" / "cases" / new / "data.yaml").is_file()
        header = (pipelines / new / "pipeline.yaml").read_text(encoding="utf-8")
        assert f"case: {new}\n" in header and f"params_file: pipelines/{new}/params.yaml" in header


# ===================================================================================== V16-S2


def _split_digests(root: Path, case: str) -> dict[str, tuple[int, str]]:
    frame = pd.read_parquet(FactoryPaths(root).data / "splits" / case / "assignment.parquet")
    out: dict[str, tuple[int, str]] = {}
    for name, group in frame.groupby("split", dropna=False):
        ids = sorted(group["row_id"].astype(str))
        out[str(name)] = (len(ids), hashlib.sha256("\n".join(ids).encode()).hexdigest())
    return out


@pytest.mark.parametrize(("old", "new"), list(zip(OLD, NEW, strict=True)))
def test_s2_the_split_row_id_sets_equal_those_before_the_rename(old: str, new: str, tmp_path: Path) -> None:
    root = m3.make_project(new, tmp_path)  # the case's synthetic raw data, split by the real `build_case`
    got = _split_digests(root, new)
    assert got == GOLDEN[old], f"{new}: the row-id sets of the splits changed with the rename"
    # nothing in the split derives from the name: the seed and the rules are the data contract's, and the
    # demo contract holds exactly the old contract's
    new_doc = load_document(REPO / "contracts" / "cases" / new / "data.yaml", expect=DataContract)
    old_doc = load_document(REPO / "contracts" / "cases" / old / "data.yaml", expect=DataContract)
    assert isinstance(new_doc, DataContract) and isinstance(old_doc, DataContract)
    assert new_doc.split == old_doc.split and new_doc.forbidden_features == old_doc.forbidden_features


def test_s2_the_golden_values_are_not_trivial() -> None:
    for old in OLD:
        sets = GOLDEN[old]
        assert set(sets) == {"train", "dev", "acceptance"}
        assert all(rows > 0 for rows, _ in sets.values())
        assert len({digest for _, digest in sets.values()}) == 3  # the three splits differ
    assert len({d for sets in GOLDEN.values() for _, d in sets.values()}) == 18  # and so do the cases'
