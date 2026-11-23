"""R02: Model Card numbers come from recorded evidence; limits and unknowns are stated."""

from __future__ import annotations

import re
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest

from mlops_factory.canonical import digest_json
from mlops_factory.contracts.base import iter_unknowns
from mlops_factory.contracts.manifests import EvaluationReport, MetricResult, SliceResult
from mlops_factory.lineage.freeze import FrozenCandidate, attach_evidence, freeze
from mlops_factory.lineage.model_card import (
    CardError,
    card_path,
    collect_evidence,
    render_model_card,
    write_model_card,
)
from mlops_factory.lineage.toy import ToyProject, build_toy_project

CODE = re.compile(r"`[^`]*`")
NUMBER = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?:e-?\d+)?(?![\w.])")


@pytest.fixture
def frozen(tmp_path: Path) -> tuple[ToyProject, FrozenCandidate]:
    toy = build_toy_project(tmp_path, model="npz")
    return toy, freeze(toy.paths, toy.inputs, toy.tracking)


def _report(toy: ToyProject, fc: FrozenCandidate) -> EvaluationReport:
    contract = toy.contracts_dir / "evaluation.yaml"
    from mlops_factory.contracts.registry import load_document

    return EvaluationReport(
        schema_version="factory.evaluation/v1",
        candidate=fc.digest,
        evaluation_contract=load_document(contract).content_digest(),
        evaluator=digest_json({"toy": "evaluator"}),
        data_manifest=toy.split.content_digest(),
        predictions=digest_json({"toy": "predictions"}),
        baseline_candidate=None,
        metrics=[
            MetricResult(name="average_precision", value=0.398761, ci_low=0.351234, ci_high=0.447771, n=57)
        ],
        slices=[
            SliceResult(
                name="type_l",
                metrics=[
                    MetricResult(name="average_precision", value=0.377712, ci_low=0.301, ci_high=0.4405, n=31)
                ],
                verdict="inconclusive",
            )
        ],
        verdict="inconclusive",
        reasons=["minimum improvement is pending G01"],
        isolation="native_logical",
        created_at=datetime(2026, 11, 14, 3, 0, tzinfo=UTC),
    )


def _table_numbers(card: str) -> list[float]:
    """Numbers in table rows outside code spans (identifiers, digests and dates are code spans)."""
    out = []
    for line in card.splitlines():
        if line.startswith("|") and not line.startswith("|---"):
            out += [float(x) for x in NUMBER.findall(CODE.sub("", line))]
    return out


def test_card_numbers_come_from_evidence(frozen: tuple[ToyProject, FrozenCandidate]) -> None:
    toy, fc = frozen
    report = _report(toy, fc)
    attach_evidence(toy.paths, report)
    ev = collect_evidence(toy.paths, fc.digest, toy.tracking, evaluation=report)
    card = render_model_card(ev)

    info = toy.tracking.get_run("mlrun-toy-1")
    for name, value in info.metrics.items():  # the run's recorded dev metrics, verbatim
        assert f"| `{name}` | {value!r} |" in card
    assert "| `average_precision` | 0.398761 | 0.351234 | 0.447771 | 57 |" in card
    assert "| `type_l` | `average_precision` | 0.377712 | 0.301 | 0.4405 | 31 | **inconclusive** |" in card
    for split, n in (toy.split.split_counts or {}).items():
        assert f"| `{split}` | {n} |" in card
    assert f"| `train_positive_not_fitted` | {toy.split.exclusions[0].count} |" in card
    assert "| wall seconds | 12.5 |" in card and "| peak RSS MiB | 187.5 |" in card
    assert "| `threshold` | 0.6125 |" in card
    assert f"version {fc.manifest.run.mlflow_model_version} (numeric" in card

    # every number shown in a table is one of the recorded values
    dep = ev.deployment
    assert dep is not None
    recorded = {
        *info.metrics.values(),
        *(v for m in report.metrics for v in (m.value, m.ci_low, m.ci_high, m.n)),
        *(v for s in report.slices for m in s.metrics for v in (m.value, m.ci_low, m.ci_high, m.n)),
        *(toy.split.split_counts or {}).values(),
        *(x.count for x in toy.split.exclusions),
        toy.split.row_count,
        toy.raw.row_count,
        *(v for v in toy.inputs.run.resources.model_dump().values() if v is not None),
        toy.inputs.run.attempt,
        toy.inputs.trial.seed,
        fc.manifest.run.mlflow_model_version,
        *(v for v in fc.manifest.inference_config.values() if isinstance(v, int | float)),
        *dep.slo.model_dump().values(),
        dep.batch_max_failed_row_rate,
    }
    shown = _table_numbers(card)
    assert shown and set(shown) <= {float(v) for v in recorded if v is not None}

    # change the evidence -> the card changes with it (nothing is typed into the generator)
    toy.tracking.add_run(replace(info, metrics={**info.metrics, "dev_average_precision": 0.271828}))
    card2 = render_model_card(collect_evidence(toy.paths, fc.digest, toy.tracking, evaluation=report))
    assert "| `dev_average_precision` | 0.271828 |" in card2 and "0.412345" not in card2

    # evidence that does not belong to this candidate is refused
    other = report.model_copy(update={"candidate": digest_json({"other": "candidate"})})
    with pytest.raises(CardError, match="another candidate"):
        render_model_card(replace(ev, evaluation=EvaluationReport.model_validate(other.model_dump())))
    changed = ev.business.model_copy(update={"decision": "something else"})
    with pytest.raises(CardError, match="business contract differs"):
        render_model_card(replace(ev, business=changed))
    with pytest.raises(CardError, match="tracking run"):
        render_model_card(replace(ev, run_info=replace(ev.run_info, run_id="mlrun-other")))


def test_card_states_limits_and_unknowns(frozen: tuple[ToyProject, FrozenCandidate]) -> None:
    toy, fc = frozen
    ev = collect_evidence(toy.paths, fc.digest, toy.tracking)
    card = render_model_card(ev)

    # intended use and what the model is not for, from the business contract
    assert f"**Decision supported**: {ev.business.decision}" in card
    for use in [*ev.business.non_applicable_uses, *ev.business.prohibited_uses]:
        assert f"- {use}" in card
    # data limits
    for limit in ev.data.known_limits:
        assert f"- {limit}" in card
    assert "Synthetic data: the model learned generated rules" in card
    assert "never treated as negatives" in card
    assert "Pretrained public models: none" in card
    # no acceptance evaluation and no release yet: pending, never filled in
    assert "**pending: no acceptance evaluation yet.**" in card and "must not be promoted" in card
    assert "**pending: not deployed.**" in card
    assert "- evaluation report: **pending**" in card
    # every unknown of the referenced contracts with its owner, resolving task and blocked operations
    # (anomaly's evaluation thresholds were decided in v2, ADR-0026; the loss assumption is pending)
    docs = {"business": ev.business, "data": ev.data, "evaluation": ev.evaluation_contract}
    unknowns = [(label, path, u) for label, doc in docs.items() for path, u in iter_unknowns(doc)]
    assert any(label == "business" for label, _p, _u in unknowns)
    for label, path, u in unknowns:
        line = next(x for x in card.splitlines() if x.startswith(f"- `{label}{path[1:]}`"))
        assert "**unknown**" in line and f"`{u.owner.value}`" in line and f"`{u.resolution_task}`" in line
        assert all(f"`{op.value}`" in line for op in u.blocks)
    assert "resolved by `G01`" in card
    # monitoring from the deployment contract; drift monitoring is pending
    assert f"| `p95_latency_ms` | {ev.deployment.slo.p95_latency_ms!r} |" in card  # type: ignore[union-attr]
    assert "monitoring: **pending** (`L02`, `O01`)" in card
    # owners by role
    assert f"| `business_owner` | {ev.business.owner.name} | business contract |" in card
    assert f"| `evaluation_owner` | {ev.evaluation_contract.owner.name} | evaluation contract |" in card

    # without a deployment contract the monitoring and operator are stated as pending/unknown
    (toy.contracts_dir / "deployment.yaml").unlink()
    bare = render_model_card(collect_evidence(toy.paths, fc.digest, toy.tracking))
    assert "**pending**: no deployment contract supplied" in bare
    assert "| `model_operator` | **unknown** | deployment contract |" in bare

    path = write_model_card(toy.paths, ev)
    assert path == card_path(toy.paths, ev.candidate) and path.is_relative_to(toy.paths.reports)
    assert path.read_text(encoding="utf-8") == card
