"""H14: milestone M11 is accepted wherever a milestone is listed; contract v1 is unchanged (ADR-0076)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import get_args

from mlops_factory.canonical import digest_bytes, digest_file
from mlops_factory.contracts import tasks as task_contract
from mlops_factory.contracts.registry import schema_drift
from mlops_factory.contracts.v1_guard import (
    STRUCTURAL_EXCEPTIONS,
    TASK_MILESTONES_LISTED,
    TASK_MILESTONES_NOW,
    TASK_SCHEMA,
    load_v1_digests,
    verify_v1,
)
from mlops_factory.harness.tasks import all_tasks
from mlops_factory.report.coverage import MILESTONES

ROOT = Path(__file__).resolve().parents[2]
EVERY = tuple(f"M{i}" for i in range(len(task_contract.MILESTONES)))  # one list (ADR-0089)
M11_IDS = {"H14", "A01", "A02", "A03", "A04", "A05", "A06", "A07", "K13", "T11"}
QUICK_TASKS = ("A01", "A02", "A03", "A04", "A05", "A06", "A07")
QUICK_DIR = "src/mlops_factory/quick/"
SHARED_FILES = (
    "pyproject.toml",
    "uv.lock",
    "tests/conftest.py",
    "src/mlops_factory/cli/main.py",
    "docs/dev/materials.yaml",
    "CLAUDE.md",
    "docs/dev/PLAN.md",
)


def _dump(doc: dict) -> str:
    """The way `export_schemas` writes a schema."""
    return json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def _m11() -> dict[str, task_contract.TaskSpec]:
    return {i: t for i, t in all_tasks(ROOT).items() if t.milestone == "M11"}


def test_the_task_model_the_schema_the_guard_and_the_coverage_agree_on_the_milestones() -> None:
    assert get_args(task_contract.TaskSpec.model_fields["milestone"].annotation) == EVERY
    assert TASK_MILESTONES_NOW == EVERY
    assert MILESTONES == EVERY
    schema = json.loads((ROOT / TASK_SCHEMA).read_text(encoding="utf-8"))
    assert tuple(schema["properties"]["milestone"]["enum"]) == EVERY
    assert "M11" in EVERY


def test_the_generated_schemas_match_the_models(tmp_path: Path) -> None:
    """`schema check` semantics: each committed schema equals what the models generate."""
    assert not schema_drift(ROOT / "contracts/schemas/v1", tmp_path)


def test_contract_v1_still_verifies_with_the_wider_milestone_list() -> None:
    report = verify_v1(ROOT)
    assert report.ok, report
    assert report.changed == () and report.missing == ()


def test_only_the_task_schema_differs_structurally_from_the_listed_v1_form() -> None:
    """Every listed v1 file keeps its digest, but the task schema differs only in the milestone enum."""
    assert set(STRUCTURAL_EXCEPTIONS) == {TASK_SCHEMA}
    assert EVERY[:6] == TASK_MILESTONES_LISTED
    listed = load_v1_digests()
    assert TASK_SCHEMA in listed
    for rel, digest in listed.items():
        if rel == TASK_SCHEMA:
            continue
        assert digest_file(ROOT / rel) == digest, f"{rel} changed"
    path = ROOT / TASK_SCHEMA
    assert digest_file(path) != listed[TASK_SCHEMA]  # widened in place (M0..M11), so not byte-identical
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert tuple(doc["properties"]["milestone"]["enum"]) == EVERY
    doc["properties"]["milestone"]["enum"] = list(TASK_MILESTONES_LISTED)
    assert digest_bytes(_dump(doc).encode("utf-8")) == listed[TASK_SCHEMA]  # nothing else in the file changed


def test_a_task_schema_with_another_difference_is_still_reported_as_changed(tmp_path: Path) -> None:
    """The structural check is not a blanket pass: an extra change to the task schema is `changed`."""
    listed = load_v1_digests()
    tampered = json.loads((ROOT / TASK_SCHEMA).read_text(encoding="utf-8"))
    tampered["properties"]["id"]["description"] = "tampered"
    target = tmp_path / TASK_SCHEMA
    target.parent.mkdir(parents=True)
    target.write_text(_dump(tampered), encoding="utf-8")
    assert not STRUCTURAL_EXCEPTIONS[TASK_SCHEMA](target, listed[TASK_SCHEMA])
    # and a different enum (M11 dropped) is rejected too
    narrowed = json.loads((ROOT / TASK_SCHEMA).read_text(encoding="utf-8"))
    narrowed["properties"]["milestone"]["enum"] = list(EVERY[:-1])
    target.write_text(_dump(narrowed), encoding="utf-8")
    assert not STRUCTURAL_EXCEPTIONS[TASK_SCHEMA](target, listed[TASK_SCHEMA])


def test_the_m11_tasks_load_with_their_milestone() -> None:
    assert set(_m11()) == M11_IDS


def test_no_m11_task_may_use_the_acceptance_data_or_change_the_evaluation() -> None:
    forbidden = ("acceptance", "holdout", "contracts/policy", "contracts/cases/*/evaluation")
    protected = (
        "src/mlops_factory/policy",
        "src/mlops_factory/evaluation",
        "src/mlops_factory/control",
        "src/mlops_factory/harness",
        "tasks/",
        ".claude/",
    )
    h14_contract_prefixes = ("contracts/schemas/", "src/mlops_factory/contracts/")
    for t in _m11().values():
        for p in t.allowed_paths:
            assert not any(f in p for f in forbidden), f"{t.id}: {p}"
            assert not p.startswith(protected), f"{t.id}: {p}"
            if t.id == "H14":
                # the milestone enum (like H12) and its readers: the only contract paths an M11 task may name
                assert "contracts/" not in p or p.startswith(h14_contract_prefixes), f"{t.id}: {p}"
            else:
                assert "contracts/" not in p, f"{t.id}: {p}"
                assert p not in SHARED_FILES, f"{t.id}: {p} is a shared file (the main session integrates it)"
    h14 = _m11()["H14"]
    assert "src/mlops_factory/report/coverage.py" in h14.allowed_paths


def test_the_quick_package_tasks_write_only_the_quick_package_and_tests() -> None:
    allowed_outside = {"A01": {"ARCHITECTURE.md"}, "A06": {"src/mlops_factory/cli/panels.py"}}
    m11 = _m11()
    for tid in QUICK_TASKS:
        for p in m11[tid].allowed_paths:
            assert p.startswith((QUICK_DIR, "tests/")) or p in allowed_outside.get(tid, set()), f"{tid}: {p}"
    # the two exceptions are really used (the documented row, the panels registration)
    assert "ARCHITECTURE.md" in m11["A01"].allowed_paths
    assert "src/mlops_factory/cli/panels.py" in m11["A06"].allowed_paths
    for tid in set(QUICK_TASKS) - set(allowed_outside):
        assert not any(not p.startswith((QUICK_DIR, "tests/")) for p in m11[tid].allowed_paths), tid
    assert not any(p == "ARCHITECTURE.md" for tid in QUICK_TASKS[1:] for p in m11[tid].allowed_paths)


def test_the_adr_keeps_the_human_boundaries() -> None:
    """ADR-0076 adds a dev-only sandbox: no acceptance, no ledger entity, no verdict word."""
    adr = (ROOT / "docs/dev/adr/0076-quick-modeling.md").read_text(encoding="utf-8")
    for key in (
        "受入評価・holdout・permit・配備・Registry・候補の固定には接続しない",
        "それらを実行せず、接続もしない",
        "保護 path",
        "読み取りの再利用だけ",
        "台帳には監査イベントだけを残す",
        "job の行は作らず",
        "予算の予約は使わない",
        "台帳に project の実体は作らない",
        "人が設定する",
        "自動で付けない",
        "test は1回だけ使う",
        "楽観的",
    ):
        assert key in adr, key
    # the word for a pass is named only to forbid it: every line that contains it also says it is not used
    lines = [ln for ln in adr.splitlines() if "合格" in ln]
    assert lines
    for ln in lines:
        assert "使わない" in ln, ln
    assert "「合格」「不合格」「配備可」「因果」の語を使わない" in adr
    for verdict in ("better", "worse", "no_detectable_difference", "inconclusive"):
        assert verdict in adr, verdict
