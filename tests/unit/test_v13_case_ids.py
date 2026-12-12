"""V13-S1: the six case names live in one table; replacing literals with it changed nothing (ADR-0086).

The old literal values are pinned here on purpose (they are not read back from the module under test). The
switch to the `<case>_demo` ids is V16; until then every active id is the old name.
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


def test_the_active_ids_are_still_the_old_names_so_nothing_changes() -> None:
    assert caseids.ACTIVE_NAMING == "legacy"  # V16 flips this one constant
    assert caseids.active_case_ids() == OLD
    assert caseids.known_case_ids() == OLD
    assert caseids.default_case() == "anomaly"
    assert caseids.active_case_ids() == tuple(CONTRACT_CASES)  # same order as the contract v1 enumeration
    assert [caseids.active(c) for c in OLD] == list(OLD)
    assert [caseids.active(c) for c in NEW] == list(OLD)  # a demo name resolves to the id in use now
    assert caseids.active_case_ids(naming="demo") == NEW  # what the flip will give
    assert [caseids.active(c, naming="demo") for c in OLD] == list(NEW)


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
        # (V15) contracts/cases also holds the contracts of the _demo ids, as new files next to the old ones
        expected = set(OLD) | set(NEW) if label == "contracts/cases" else set(OLD)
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


def test_today_old_names_are_accepted_and_demo_names_are_not_yet_in_use() -> None:
    assert [caseids.parse_input(c) for c in OLD] == list(OLD)
    assert all(caseids.rejection_hint(c) is None for c in OLD)  # nothing is rejected before the switch
    for new in NEW:
        with pytest.raises(CaseIdError, match="not in use yet"):
            caseids.parse_input(new)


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
    assert caseids.tabular_cases() == ("anomaly", "fraud", "forecast", "recommendation")
    assert caseids.neural_cases() == ("vision", "nlp")
    assert caseids.tabular_cases(naming="demo") == (
        "anomaly_demo",
        "fraud_demo",
        "forecast_demo",
        "recommendation_demo",
    )
    assert caseids.neural_cases(naming="demo") == ("vision_demo", "nlp_demo")
    assert set(caseids.tabular_cases()) | set(caseids.neural_cases()) == set(OLD)
    assert not set(caseids.tabular_cases()) & set(caseids.neural_cases())


def test_bench_slo_table_is_unchanged() -> None:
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
    old = {
        "anomaly": tabular,
        "fraud": tabular,
        "forecast": tabular,
        "recommendation": tabular,
        "vision": neural,
        "nlp": neural,
    }
    assert old == INITIAL_SLO
    assert list(INITIAL_SLO) == list(OLD[:4]) + list(OLD[4:])  # same key order as before


def test_testing_m3_case_tuples_are_unchanged() -> None:
    m3 = importlib.import_module("mlops_factory.testing.m3")
    assert m3.CASES == ("fraud", "forecast", "recommendation", "vision", "nlp")
    assert m3.ALL_CASES == ("anomaly", "fraud", "forecast", "recommendation", "vision", "nlp")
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
def test_explain_case_constants_are_unchanged(module: str, old: str) -> None:
    mod = importlib.import_module(module)
    assert old == mod.CASE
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

    from mlops_factory.console.readmodels.models import CaseName
    from mlops_factory.contracts.base import CaseId

    active = caseids.active_case_ids()
    assert tuple(CONTRACT_CASES) == active, "contracts.base.CASES disagrees with caseids (V16 checklist)"
    assert tuple(get_args(CaseId)) == active, "contracts.base.CaseId disagrees with caseids (V16 checklist)"
    assert tuple(get_args(CaseName)) == active, "console CaseName disagrees with caseids (V16 checklist)"
    m3 = importlib.import_module("mlops_factory.testing.m3")
    assert active == m3.ALL_CASES
    from mlops_factory.bench.slo import INITIAL_SLO

    assert tuple(INITIAL_SLO) == active
    for case in OLD:
        mod = importlib.import_module(
            "mlops_factory.explain." + ("anomaly" if case == "anomaly" else f"cases.{case}")
        )
        assert caseids.active(case) == mod.CASE


def test_active_naming_is_one_of_the_two_values() -> None:
    assert caseids.ACTIVE_NAMING in ("legacy", "demo")  # tests never patch it: pass `naming=` instead
