"""C01: contracts and manifests reject what the design forbids."""

from __future__ import annotations

import copy
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from mlops_factory.contracts.base import Operation, blocked_operations
from mlops_factory.contracts.manifests import CandidateManifest, EvaluationReport, ReleasePermit
from mlops_factory.contracts.registry import (
    DocumentError,
    check_reference_graph,
    load_document,
    parse_document,
    schema_drift,
)
from mlops_factory.testing import examples as ex

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("name", sorted(ex.VALID_BUILDERS))
def test_valid_examples_parse(name: str) -> None:
    parse_document(ex.VALID_BUILDERS[name]())


def _set(doc: dict[str, Any], dotted: str, value: Any) -> dict[str, Any]:
    doc = copy.deepcopy(doc)
    cur: Any = doc
    keys = dotted.split(".")
    for k in keys[:-1]:
        cur = cur[int(k)] if k.isdigit() else cur[k]
    last = keys[-1]
    if value is _DELETE:
        del cur[last]
    elif last.isdigit():
        cur[int(last)] = value
    else:
        cur[last] = value
    return doc


_DELETE = object()

INVALID: list[tuple[str, Callable[[], dict[str, Any]], str, Any, str]] = [
    # (id, builder, field, value, expected error fragment)
    ("metric-unit-missing", ex.business, "primary_metric.unit", _DELETE, "unit"),
    ("metric-direction-bad", ex.business, "primary_metric.direction", "up", "direction"),
    ("negative-budget", ex.experiment, "budgets.lite.max_cpu_hours", -1, "greater than or equal"),
    ("zero-trials", ex.experiment, "budgets.lite.max_trials_per_request", 0, "greater than 0"),
    ("naive-datetime", ex.data_manifest, "created_at", "2026-11-14T00:00:00", "timezone"),
    ("tz-unprovided-without-assumption", ex.data, "time.assumption", None, "assumption"),
    ("unknown-without-owner", ex.evaluation, "min_improvement.owner", _DELETE, "owner"),
    ("unknown-without-blocks", ex.evaluation, "min_improvement.blocks", [], "at least 1"),
    (
        "unknown-not-allowed-for-owner",
        ex.business,
        "owner",
        {"unknown": True, "owner": "agent", "resolution_task": "C02", "blocks": ["deploy"], "note": "x"},
        "owner",
    ),
    ("extra-field", ex.candidate, "evaluation_report", ex.D, "Extra inputs are not permitted"),
    ("self-digest-field", ex.candidate, "digest", ex.D, "Extra inputs are not permitted"),
    ("bad-digest", ex.candidate, "uv_lock", "sha256:XYZ", "String should match pattern"),
    ("abs-path", ex.candidate, "artifacts.0.path", "/etc/passwd", "project-relative"),
    ("dotdot-path", ex.candidate, "artifacts.0.path", "../x.skops", "project-relative"),
    ("pickle-loader", ex.candidate, "artifacts.0.loader", "pickle", "loader"),
    ("agent-self-approval", ex.permit, "approved_by.role", "agent", "human role"),
    ("permit-window", ex.permit, "expires_at", ex.T0, "expires before"),
    ("agent-grant", ex.autonomy, "standing_grants.0.granted_by", "agent", "cannot grant"),
    ("agent-owns-decision", ex.autonomy, "human_decisions.0.owner_role", "agent", "cannot be owned"),
    ("split-sum", ex.data, "split.fractions.train", 0.7, "sum to 1"),
    ("unarrived-label-negative", ex.data, "label.unarrived_is_negative", True, "unarrived_is_negative"),
    ("label-not-declared", ex.data, "label.column", "nope", "not declared"),
    ("forbidden-col-no-reason", ex.data, "columns.2.reason", None, "needs a reason"),
    ("no-baseline", ex.experiment, "models.0.role", "comparison", "baseline"),
    ("run-failed-no-class", ex.run_record, "state", "failed", "failure class"),
    ("feedback-correction-no-ref", ex.feedback, "version", 2, "must reference"),
    ("feedback-time-order", ex.feedback, "recorded_at", "2026-11-13T00:00:00Z", "before it was observed"),
    ("infinite-metric", ex.evaluation_report, "metrics.0.value", float("inf"), "finite"),
    ("holdout-cap", ex.evaluation, "max_candidates_per_holdout", 11, "less than or equal"),
]


@pytest.mark.parametrize(
    ("case_id", "builder", "field", "value", "fragment"), INVALID, ids=[x[0] for x in INVALID]
)
def test_invalid_documents_rejected(
    case_id: str, builder: Callable[[], dict[str, Any]], field: str, value: Any, fragment: str
) -> None:
    with pytest.raises(DocumentError) as err:
        parse_document(_set(builder(), field, value))
    assert re.search(re.escape(fragment), str(err.value), re.I), str(err.value)


@pytest.mark.parametrize(
    "path", sorted((ROOT / "fixtures/contracts/invalid").glob("*")), ids=lambda p: p.name
)
def test_invalid_fixture_files(path: Path) -> None:
    first = path.read_text().splitlines()[0]
    expected = first.split("expect:", 1)[1].strip() if "expect:" in first else "non-finite"
    with pytest.raises(DocumentError) as err:
        load_document(path)
    assert expected in str(err.value), str(err.value)


def test_unknown_values_block_only_their_operations() -> None:
    doc = parse_document(ex.evaluation())
    blocked = blocked_operations(doc)
    assert set(blocked) == {Operation.evaluate, Operation.approve_release}
    assert Operation.submit_trial not in blocked


def test_utc_normalization() -> None:
    doc = parse_document(_set(ex.data_manifest(), "created_at", "2026-11-14T09:00:00+09:00"))
    assert doc.created_at.isoformat() == "2026-11-14T00:00:00+00:00"  # type: ignore[attr-defined]


def test_reference_chain_is_acyclic_and_self_reference_detected() -> None:
    cand = CandidateManifest.model_validate(ex.candidate())
    rep = EvaluationReport.model_validate(ex.evaluation_report(cand.content_digest()))
    per = ReleasePermit.model_validate(ex.permit(cand.content_digest(), rep.content_digest()))
    index = {d.content_digest(): d for d in (cand, rep, per)}
    assert check_reference_graph(index) == []
    # a mis-indexed (self-claimed) digest is reported
    bogus = {ex.D: cand}
    assert any("does not match" in p for p in check_reference_graph(bogus))


def test_reference_cycle_reported_for_claimed_digests() -> None:
    a = EvaluationReport.model_validate(ex.evaluation_report(ex.D2))
    b = EvaluationReport.model_validate(ex.evaluation_report(a.content_digest()))
    # pretend `a` was stored under a claimed digest that b's content points back to
    forged = {a.content_digest(): b, b.content_digest(): a}
    problems = check_reference_graph(forged)
    assert any("does not match" in p for p in problems)


def test_committed_json_schemas_match_code(tmp_path: Path) -> None:
    drift = schema_drift(ROOT / "contracts/schemas/v1", tmp_path)
    assert drift == [], f"run `uv run factory schema export` (drift: {drift})"


def test_model_digest_follows_adr_datetime_format() -> None:
    """Review fix: content_digest must equal an independent ADR-0004 implementation."""
    from mlops_factory.canonical import digest_json

    raw = ex.data_manifest()
    doc = parse_document(raw)
    expected = dict(raw)
    expected["created_at"] = "2026-11-14T00:00:00.000000Z"
    expected["source"] = {**raw["source"], "retrieved_at": "2026-11-14T00:00:00.000000Z"}
    full = {**doc.model_dump(mode="json"), **{k: expected[k] for k in ("created_at", "source")}}
    full["source"] = {**doc.model_dump(mode="json")["source"], "retrieved_at": "2026-11-14T00:00:00.000000Z"}
    assert doc.content_digest() == digest_json(full)
