"""V13-S1: the six case names live in one table (ADR-0086); V16 flipped the table to the `<case>_demo` ids.

The old and the new literal values are pinned here on purpose (they are not read back from the module under
test). V13 replaced the literals with the table and nothing changed; V16 flipped `ACTIVE_NAMING` and every
piece that lists the cases followed (the flip guard at the end compares them with the table).
"""

from __future__ import annotations

import ast
import importlib
import re
from pathlib import Path

import pytest

from mlops_factory import caseids
from mlops_factory.caseids import CaseIdError
from mlops_factory.contracts.base import CASES as CONTRACT_CASES
from mlops_factory.contracts.demo_contracts import DEMO_CASES

ROOT = Path(__file__).resolve().parents[2]
OLD = ("anomaly", "fraud", "forecast", "recommendation", "vision", "nlp")
NEW = tuple(f"{c}_demo" for c in OLD)


# --- the table ---


def test_mapping_is_a_bijection_between_old_and_new_names() -> None:
    assert caseids.legacy_names() == OLD
    assert [caseids.canonical(c) for c in OLD] == list(NEW)
    assert [caseids.legacy_name(c) for c in NEW] == list(OLD)
    assert len({caseids.canonical(c) for c in OLD}) == 6
    for old, new in zip(OLD, NEW, strict=True):
        assert caseids.canonical(new) == new  # a demo name maps to itself
        assert caseids.legacy_name(old) == old
        assert caseids.legacy_name(caseids.canonical(old)) == old


def test_old_and_new_names_do_not_collide_and_are_valid_ids() -> None:
    assert not set(OLD) & set(NEW)
    assert caseids.all_known_names() == frozenset(OLD) | frozenset(NEW)
    assert len(caseids.all_known_names()) == 12
    for (
        name
    ) in caseids.all_known_names():  # `[a-z0-9_]` only (ADR-0086 background): a safe directory/package name
        assert re.fullmatch(r"[a-z][a-z0-9_]*", name)
    assert [caseids.is_legacy_name(n) for n in OLD] == [True] * 6
    assert [caseids.is_legacy_name(n) for n in NEW] == [False] * 6


def test_the_active_ids_are_the_demo_names_since_v16() -> None:
    assert caseids.ACTIVE_NAMING == "demo"  # V16 flipped this one constant
    assert caseids.active_case_ids() == NEW
    assert caseids.known_case_ids() == NEW
    assert caseids.ACTIVE_CASES == NEW
    assert caseids.default_case() == "anomaly_demo"
    assert caseids.active_case_ids() == tuple(DEMO_CASES)  # same order as the demo contract versions
    assert tuple(CONTRACT_CASES) == OLD  # the v1 enumeration keeps the old ids (V15 decision)
    assert [caseids.active(c) for c in OLD] == list(NEW)  # an old name resolves to the id in use now
    assert [caseids.active(c) for c in NEW] == list(NEW)
    assert caseids.active_case_ids(naming="legacy") == OLD  # what reading an old record maps from
    assert [caseids.active(c, naming="legacy") for c in NEW] == list(OLD)


def test_the_contract_enum_and_directories_on_disk_are_all_known() -> None:
    from typing import get_args

    from mlops_factory.contracts.base import CaseId

    assert tuple(get_args(CaseId)) == OLD == caseids.legacy_names()
    dirs = {
        "contracts/cases": ROOT / "contracts" / "cases",
        "pipelines": ROOT / "pipelines",
        "src/mlops_factory/cases": ROOT / "src" / "mlops_factory" / "cases",
    }
    for label, d in dirs.items():
        found = {p.name for p in d.iterdir() if p.is_dir() and not p.name.startswith(("_", "."))}
        assert found, label
        # (V15) contracts/cases also holds the old ids' contracts next to the new ones (v1 files stay);
        # (V16) the packages and the pipelines are named by the demo ids only
        expected = set(OLD) | set(NEW) if label == "contracts/cases" else set(NEW)
        assert found == expected, (label, found ^ expected)  # nothing unknown, nothing missing
        assert found <= caseids.all_known_names()


# --- identity for the holdout ---


def test_holdout_identity_case_is_the_old_name_for_all_six() -> None:
    assert [caseids.holdout_case(c) for c in OLD] == list(OLD)
    assert [caseids.holdout_case(c) for c in NEW] == list(OLD)  # a demo case keeps the name its holdout had
    for naming in ("legacy", "demo"):  # the flip does not change it
        assert [caseids.holdout_case(caseids.active(c, naming=naming)) for c in OLD] == list(OLD)


# --- rejection of old names as new input ---


def test_legacy_name_as_new_input_is_rejected_with_a_hint_naming_the_new_id_after_the_flip() -> None:
    for old, new in zip(OLD, NEW, strict=True):
        hint = caseids.rejection_hint(old, naming="demo")
        assert hint is not None and new in hint and old in hint
        with pytest.raises(CaseIdError, match=re.escape(new)):
            caseids.parse_input(old, naming="demo")
        assert caseids.parse_input(new, naming="demo") == new
        assert caseids.rejection_hint(new, naming="demo") is None


def test_after_the_switch_demo_names_are_accepted_and_old_names_are_refused_with_a_hint() -> None:
    assert [caseids.parse_input(c) for c in NEW] == list(NEW)
    for old, new in zip(OLD, NEW, strict=True):
        hint = caseids.rejection_hint(old)  # the active naming is `demo`
        assert hint is not None and new in hint
        with pytest.raises(CaseIdError, match=re.escape(new)):
            caseids.parse_input(old)
    # the old naming, asked for explicitly (reading old records), still behaves as it did before the switch
    assert [caseids.parse_input(c, naming="legacy") for c in OLD] == list(OLD)
    assert all(caseids.rejection_hint(c, naming="legacy") is None for c in OLD)
    for new in NEW:
        with pytest.raises(CaseIdError, match="not in use"):
            caseids.parse_input(new, naming="legacy")


HOSTILE = [
    "",
    " ",
    " fraud",
    "fraud ",
    "fraud\n",
    "Fraud",
    "FRAUD",
    "Fraud_Demo",
    "fraud_DEMO",
    "fraud-demo",
    "fraud_demo_demo",
    "all",
    "fraud/../anomaly",
    "../fraud",
    "fraud/",
    "/fraud",
    "fraud\\nlp",
    "fraud\x00",
    "fraud,nlp",
    "ｆｒａｕｄ",  # full-width letters
    "frаud",  # a Cyrillic "а"
    "fraud​",  # zero width space
    "不正",
    "frau",
    "fraud_",
    "_fraud",
    "__init__",
]


@pytest.mark.parametrize("naming", ["legacy", "demo"])
@pytest.mark.parametrize("name", HOSTILE)
def test_hostile_inputs_are_unknown_for_every_lookup(name: str, naming: caseids.Naming) -> None:
    assert name not in caseids.all_known_names()
    assert caseids.is_legacy_name(name) is False
    assert caseids.rejection_hint(name, naming=naming) is None  # not a *legacy* name: nothing to point to
    for fn in (caseids.canonical, caseids.legacy_name, caseids.holdout_case, caseids.active):
        with pytest.raises(CaseIdError):
            fn(name)
    with pytest.raises(CaseIdError):
        caseids.parse_input(name, naming=naming)


@pytest.mark.parametrize("value", [None, 0, 1.5, b"fraud", ("fraud",), ["fraud"], {"fraud"}, object()])
def test_non_string_input_is_rejected(value: object) -> None:
    assert caseids.is_legacy_name(value) is False
    with pytest.raises(CaseIdError):
        caseids.parse_input(value)
    with pytest.raises(CaseIdError):
        caseids.canonical(value)  # ty: ignore[invalid-argument-type]


def test_case_id_error_is_a_value_error() -> None:
    assert issubclass(CaseIdError, ValueError)


# --- the replaced sites: the values equal what the old literals gave ---


def test_groups_equal_the_old_literal_tuples() -> None:
    assert caseids.tabular_cases(naming="legacy") == ("anomaly", "fraud", "forecast", "recommendation")
    assert caseids.neural_cases(naming="legacy") == ("vision", "nlp")
    assert caseids.tabular_cases() == (
        "anomaly_demo",
        "fraud_demo",
        "forecast_demo",
        "recommendation_demo",
    )
    assert caseids.neural_cases() == ("vision_demo", "nlp_demo")
    assert set(caseids.tabular_cases()) | set(caseids.neural_cases()) == set(NEW)
    assert not set(caseids.tabular_cases()) & set(caseids.neural_cases())


def test_bench_slo_table_values_are_unchanged_and_keyed_by_the_demo_ids() -> None:
    from mlops_factory.bench.slo import INITIAL_SLO

    tabular = {
        "p95_latency_ms": 300.0,
        "max_error_rate": 0.01,
        "rollback_seconds": 30.0,
        "load_rps": 5.0,
        "load_seconds": 120.0,
    }
    neural = {
        "p95_latency_ms": 2000.0,
        "max_error_rate": 0.01,
        "rollback_seconds": 30.0,
        "load_rps": 1.0,
        "load_seconds": 120.0,
    }
    expected = {
        "anomaly_demo": tabular,
        "fraud_demo": tabular,
        "forecast_demo": tabular,
        "recommendation_demo": tabular,
        "vision_demo": neural,
        "nlp_demo": neural,
    }
    assert expected == INITIAL_SLO
    assert list(INITIAL_SLO) == list(NEW)  # same key order as before


def test_testing_m3_case_tuples_are_the_demo_ids_in_the_same_order() -> None:
    m3 = importlib.import_module("mlops_factory.testing.m3")
    assert m3.CASES == ("fraud_demo", "forecast_demo", "recommendation_demo", "vision_demo", "nlp_demo")
    assert m3.ALL_CASES == NEW
    assert isinstance(m3.CASES, tuple) and isinstance(m3.ALL_CASES, tuple)


@pytest.mark.parametrize(
    ("module", "old"),
    [
        ("mlops_factory.explain.anomaly", "anomaly"),
        ("mlops_factory.explain.cases.fraud", "fraud"),
        ("mlops_factory.explain.cases.forecast", "forecast"),
        ("mlops_factory.explain.cases.recommendation", "recommendation"),
        ("mlops_factory.explain.cases.vision", "vision"),
        ("mlops_factory.explain.cases.nlp", "nlp"),
    ],
)
def test_explain_case_constants_are_the_demo_ids(module: str, old: str) -> None:
    mod = importlib.import_module(module)
    assert f"{old}_demo" == mod.CASE
    assert type(mod.CASE) is str


def test_the_console_case_name_literal_matches_the_table() -> None:
    # `CaseName` is a typing.Literal (it cannot be built from a function), so it stays a literal; this test is
    # what keeps it in step with the table.
    from typing import get_args

    from mlops_factory.console.readmodels.models import CaseName

    assert tuple(get_args(CaseName)) == caseids.active_case_ids()


# --- a scoped guard against re-introducing the literal lists ---


def _literal_case_collections(src: str) -> list[int]:
    """Line numbers of tuple/list/set displays holding two or more of the six names as string literals."""
    out = []
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Tuple | ast.List | ast.Set):
            names = [e.value for e in node.elts if isinstance(e, ast.Constant) and e.value in OLD]
            if len(names) >= 2:
                out.append(node.lineno)
    return out


def test_the_collection_finder_sees_multiline_and_starred_lists() -> None:
    assert _literal_case_collections('X = ("fraud",\n "nlp")') == [1]
    assert _literal_case_collections('X = ["anomaly", *OTHERS, "vision"]') == [1]
    assert _literal_case_collections('X = {"fraud", "forecast", "nlp"}') == [1]
    assert _literal_case_collections('X = ("fraud", "baseline")') == []  # one name is a lookup, not a list
    assert _literal_case_collections("X = caseids.active_case_ids()") == []


@pytest.mark.parametrize(
    "rel",
    [
        "src/mlops_factory/bench/slo.py",
        "src/mlops_factory/testing/m3.py",
        "src/mlops_factory/explain/anomaly.py",
        "src/mlops_factory/explain/cases/fraud.py",
        "src/mlops_factory/explain/cases/forecast.py",
        "src/mlops_factory/explain/cases/recommendation.py",
        "src/mlops_factory/explain/cases/vision.py",
        "src/mlops_factory/explain/cases/nlp.py",
    ],
)
def test_replaced_modules_do_not_keep_a_literal_list_of_case_names(rel: str) -> None:
    src = (ROOT / rel).read_text(encoding="utf-8")
    code = "\n".join(line for line in src.splitlines() if not line.lstrip().startswith("#"))
    assert "caseids" in code, rel
    assert not _literal_case_collections(src), f"{rel} lists case names literally; use mlops_factory.caseids"
    assert not re.search(r"""^CASE\s*=\s*["']""", code, flags=re.M), f"{rel} fixes its case id as a literal"


def test_caseids_has_no_package_imports() -> None:
    # protected code and contracts may import it later, so it must not import them back
    src = (ROOT / "src" / "mlops_factory" / "caseids.py").read_text(encoding="utf-8")
    assert not re.search(r"^\s*(from|import)\s+mlops_factory", src, flags=re.M)


# --- naming is validated ---


@pytest.mark.parametrize(
    "bogus", ["bogus", "Legacy", "DEMO", "", " legacy", "demo ", 0, 1.5, b"demo", ("demo",), True]
)
def test_a_naming_that_is_not_exactly_legacy_or_demo_is_refused_everywhere(bogus: object) -> None:
    with pytest.raises(CaseIdError, match="naming"):
        caseids.active("fraud", naming=bogus)  # ty: ignore[invalid-argument-type]
    with pytest.raises(CaseIdError, match="naming"):
        caseids.active_case_ids(naming=bogus)  # ty: ignore[invalid-argument-type]
    with pytest.raises(CaseIdError, match="naming"):
        caseids.rejection_hint("fraud", naming=bogus)  # ty: ignore[invalid-argument-type]
    with pytest.raises(CaseIdError, match="naming"):
        caseids.rejection_hint("something-else", naming=bogus)  # ty: ignore[invalid-argument-type]
    with pytest.raises(CaseIdError, match="naming"):
        caseids.parse_input("fraud", naming=bogus)  # ty: ignore[invalid-argument-type]
    with pytest.raises(CaseIdError, match="naming"):
        caseids.tabular_cases(naming=bogus)  # ty: ignore[invalid-argument-type]
    with pytest.raises(CaseIdError, match="naming"):
        caseids.neural_cases(naming=bogus)  # ty: ignore[invalid-argument-type]


def test_naming_none_means_the_active_naming() -> None:
    assert caseids.active("fraud", naming=None) == caseids.active("fraud")
    assert caseids.active_case_ids(naming=None) == caseids.active_case_ids()


# --- the flip guard: ACTIVE_NAMING cannot be flipped alone ---


def test_flip_guard_every_piece_that_lists_the_cases_agrees_with_the_active_naming() -> None:
    """Flipping `ACTIVE_NAMING` alone must fail here until V16 changes the pieces listed in caseids.py."""
    from typing import get_args

    from mlops_factory.cases import CASES as CASE_PACKAGES
    from mlops_factory.console.readmodels.models import CaseName
    from mlops_factory.contracts.base import RECORD_CASES, CaseId, RecordCaseId
    from mlops_factory.contracts.case_descriptors import BUILTIN_CASES

    active = caseids.active_case_ids()
    assert tuple(DEMO_CASES) == active, "demo_contracts.DEMO_CASES disagrees with caseids (V16 checklist)"
    assert tuple(CASE_PACKAGES) == active, "cases.CASES disagrees with caseids (V16 checklist)"
    assert tuple(d.id for d in BUILTIN_CASES) == active, "the built-in case table disagrees with caseids"
    # the v1 enumeration is the old naming, on purpose: the v1 contract files and schemas name the old ids
    assert tuple(CONTRACT_CASES) == tuple(get_args(CaseId)) == caseids.active_case_ids(naming="legacy")
    # the records of any time carry either name
    assert (
        tuple(get_args(get_args(RecordCaseId)[0]))
        == RECORD_CASES
        == (*caseids.active_case_ids(naming="legacy"), *active)
    )
    assert tuple(get_args(CaseName)) == active, "console CaseName disagrees with caseids (V16 checklist)"
    m3 = importlib.import_module("mlops_factory.testing.m3")
    assert active == m3.ALL_CASES
    from mlops_factory.bench.slo import INITIAL_SLO

    assert tuple(INITIAL_SLO) == active
    for case in OLD:  # the explain modules keep the old file names; their CASE is the id in use
        mod = importlib.import_module(
            "mlops_factory.explain." + ("anomaly" if case == "anomaly" else f"cases.{case}")
        )
        assert caseids.active(case) == mod.CASE


def test_active_naming_is_one_of_the_two_values() -> None:
    assert caseids.ACTIVE_NAMING in ("legacy", "demo")  # tests never patch it: pass `naming=` instead
