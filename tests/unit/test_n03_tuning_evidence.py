"""N03-S1 and N03-S3 (ADR-0069 sections 6-8): the search evidence in the Model Card and the acceptance report.

S1  the Model Card of a searched candidate states how many points were asked, run, failed, cancelled and
    refused, the searched ranges, the sampler and seed, the selected trial and the looks at dev, and every dev
    value is marked "OPTIMISTIC (selected on dev; not generalisation evidence)"
S3  the acceptance part of the card shows the search trials consumed and the holdout evaluations as SEPARATE
    counts (the search consumes no holdout evaluation); a candidate that no search made gets the card it got
    before, byte for byte

The searches here are loops written into a real ledger with the events the experiment controller writes
(the controller itself, with a real study, runs in the integration test); the counts expected below are the
ones this module built the events from, not read back from the report. No model is trained and nothing
touches the network.
"""

from __future__ import annotations

import copy
import hashlib
import json
import platform
import re
import time
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from mlops_factory.canonical import canonical_bytes, digest_bytes, digest_json
from mlops_factory.contracts.manifests import EvaluationReport, MetricResult, SliceResult
from mlops_factory.contracts.registry import load_document
from mlops_factory.control.budget import Budget
from mlops_factory.control.ledger import Ledger
from mlops_factory.evaluation.intake import HOLDOUT_CAP, REQUEST_CAP, Intake
from mlops_factory.lineage.freeze import FrozenCandidate, attach_evidence, freeze
from mlops_factory.lineage.model_card import CardError, collect_evidence, render_model_card
from mlops_factory.lineage.toy import ToyProject, build_toy_project
from mlops_factory.loops.experiment import store
from mlops_factory.report.cards import render_case_model_card
from mlops_factory.tuning import report as rpt
from mlops_factory.tuning.space import build_space
from mlops_factory.tuning.study import TrialRecord

REPO = Path(__file__).resolve().parents[2]
REQUEST = "req-toy-1"  # the request id of the toy project's trial spec
OPT = "OPTIMISTIC (selected on dev; not generalisation evidence)"
SEED = 0
DIGEST = "sha256:" + "d" * 64
HOLDOUT = "sha256:" + "a" * 64
STUDY = "anomaly.0123456789ab.ba9876543210.deadbeef"

# golden hashes of the cards of the toy candidate, computed with the code BEFORE N03 (no search, no ledger):
# a candidate no search made must render exactly as before
# V16 (ADR-0086): recomputed once; the cards name the case (`anomaly_demo`) and quote digests of documents
# that hold it.
# The shape is the one before N03 (no search text, asserted below); only the id and the digests moved.
GOLDEN_PLAIN = "66ea8d9bc6efa6c93abc487aedef55a2a04e927bba027e00b9044fd13ceae557"
GOLDEN_WITH_EVALUATION = "c713bcb7bb459efc279460cb9fc03cd1bf67b5f10c0de459178d49ace028cea9"
GOLDEN_CASE_CARD = "40deba3dd37e2c75be35e813a8838fb505ca7358fe4a2a0bfd3ad956f6692e6a"
# The candidate records the machine it was frozen on, and the cards print it, so the hashes above hold for one
# environment only. They are pinned to the one they were computed on: an OS update (macOS 27.0.1 -> 27.2.1,
# 2026-11-29) changed the recorded name although nothing in the renderer changed.
GOLDEN_ENVIRONMENT = {
    "platform": "macOS-27.0.1-arm64-arm-64bit",
    "python_version": "3.12.9",
    "machine": "arm64",
}


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


# ------------------------------------------------------------------ fixtures


@pytest.fixture
def golden_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """What the candidate records of this machine, fixed. Request it BEFORE `frozen`."""
    for name, value in GOLDEN_ENVIRONMENT.items():
        monkeypatch.setattr(platform, name, lambda *_, _value=value, **__: _value)


@pytest.fixture
def frozen(tmp_path: Path) -> tuple[ToyProject, FrozenCandidate]:
    toy = build_toy_project(tmp_path, model="npz")
    return toy, freeze(toy.paths, toy.inputs, toy.tracking)


def evaluation_report(toy: ToyProject, fc: FrozenCandidate) -> EvaluationReport:
    return EvaluationReport(
        schema_version="factory.evaluation/v1",
        candidate=fc.digest,
        evaluation_contract=load_document(toy.contracts_dir / "evaluation.yaml").content_digest(),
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


# ------------------------------------------------------------------ a search loop in a real ledger


def space_of_anomaly() -> Any:
    d = REPO / "contracts" / "cases" / "anomaly_demo"
    exp, data = load_document(d / "experiment.v2.yaml"), load_document(d / "data.yaml")
    return exp, build_space("anomaly_demo", "iforest", exp, forbidden_columns=data.forbidden_features)


# point -> (outcome, dev value, params). Point k is study trial k-1; proposal 0 is the range proposal.
POINTS: list[tuple[str, float | None, dict[str, Any]]] = [
    (
        "adopted",
        0.41,
        {
            "train.iforest.n_estimators": 100,
            "train.iforest.max_samples": 64,
            "train.iforest.max_features": 0.5,
        },
    ),
    (
        "kept",
        0.38,
        {
            "train.iforest.n_estimators": 20,
            "train.iforest.max_samples": 32,
            "train.iforest.max_features": 0.25,
        },
    ),
    (
        "failed",
        None,
        {
            "train.iforest.n_estimators": 300,
            "train.iforest.max_samples": 128,
            "train.iforest.max_features": 0.75,
        },
    ),
    (
        "refused",
        None,
        {
            "train.iforest.n_estimators": 100,
            "train.iforest.max_samples": 64,
            "train.iforest.max_features": 0.5,
        },
    ),
    (
        "adopted",
        0.45,
        {
            "train.iforest.n_estimators": 500,
            "train.iforest.max_samples": 256,
            "train.iforest.max_features": 0.9,
        },
    ),
    (
        "cancelled",
        None,
        {
            "train.iforest.n_estimators": 700,
            "train.iforest.max_samples": 300,
            "train.iforest.max_features": 0.6,
        },
    ),
    (
        "open",
        None,
        {
            "train.iforest.n_estimators": 900,
            "train.iforest.max_samples": 400,
            "train.iforest.max_features": 0.4,
        },
    ),
]
EXPECT = {
    "asked": 7,
    "run": 4,  # adopted, kept, failed, adopted started a trial
    "complete": 3,
    "failed": 1,
    "cancelled": 1,
    "refused": 1,
    "open": 1,
    "looks_at_dev": 4,  # the baseline + the three points that produced dev predictions
}
RANGES = {
    "train.iforest.n_estimators": {"low": 10, "high": 1000},
    "train.iforest.max_samples": {"low": 16, "high": 512},
    "train.iforest.max_features": {"low": 0.1, "high": 1.0},
}


class Loop:
    """Appends the events of an experiment search loop to the ledger, in the controller's order and shape."""

    def __init__(
        self,
        led: Ledger,
        *,
        request: str = REQUEST,
        case: str = "anomaly_demo",
        parallelism: int = 1,
        generation: int = 1,
    ) -> None:
        self.led, self.request = led, request
        exp, self.space = space_of_anomaly()
        self.exp = exp
        self.view = store.create(
            led,
            request,
            actor="test",
            generation=generation,
            detail={
                "case": case,
                "profile": "lite",
                "model": "iforest",
                "proposer": "deterministic",
                "pins": {"business_contract": DIGEST, "data_contract": DIGEST, "evaluation_contract": DIGEST},
                "tuning": {
                    "enabled": True,
                    "sampler": "tpe",
                    "seed": SEED,
                    "pruner": "none",
                    "parallelism": parallelism,
                    "trials_per_range": 3,
                    "study_cap": 6,
                    "experiment_contract_v2": DIGEST,
                },
                "source_snapshot": {"digest": DIGEST, "files": 1, "git_head": None},
                "code_root": "installed_package",
                "executed_code": DIGEST,
            },
        )

    def add(self, kind: str, **detail: Any) -> None:
        self.view = store.append(self.led, self.view, kind, "test", detail=detail)

    def go(self, state: str, **detail: Any) -> None:
        self.view = store.append(self.led, self.view, "transition", "test", to_state=state, detail=detail)

    def record(
        self, number: int, params: dict[str, Any], outcome: str, value: float | None
    ) -> dict[str, Any]:
        state = {
            "adopted": "complete",
            "kept": "complete",
            "failed": "failed",
            "refused": "failed",
            "cancelled": "cancelled",
        }[outcome]
        reason = {
            "failed": "implementation_bug",
            "refused": "refused_already_tested",
            "cancelled": "not_run",
        }.get(outcome)
        dumped: dict[str, Any] = TrialRecord.model_validate(
            {
                "case": "anomaly_demo",
                "state": state,
                "params": params,
                "value": value,
                "outcome_reason": reason,
                "tuning": {
                    "study_id": STUDY,
                    "trial_number": number,
                    "sampler": "tpe",
                    "seed": SEED,
                    "direction": "maximize",
                    "parallelism": 1,
                },
                "space_digest": self.space.digest,
                "experiment_digest": DIGEST,
                "prediction_digest": DIGEST if value is not None else None,
                "split_digest": DIGEST if value is not None else None,
            }
        ).model_dump(mode="json")
        return dumped

    def run(self, *, frozen_ref: tuple[str, str] | None = None, mid_hook: Any = None) -> None:
        metric0 = {"name": "average_precision", "value": 0.30, "low": 0.25, "high": 0.35, "rows": 100}
        self.add("observed", trial=0, outputs={}, metric=metric0, params={}, split_digest=DIGEST)
        self.go("proposing", observed=True)
        self.add(
            "proposal",
            proposal=0,
            source="deterministic",
            call=None,
            action="propose",
            reason="",
            hypothesis={},
        )
        self.go("checking", proposal=0)
        self.add(
            "range_admitted",
            proposal=0,
            space_digest=self.space.digest,
            model="iforest",
            ranges=RANGES,
            fixed={},
            dimensions=[d.model_dump(mode="json") for d in self.space.dimensions],
            expected={},
            trials_per_range=3,
        )
        self.go("proposing", proposal=0, range_admitted=True)
        trial = 0
        for k, (outcome, value, params) in enumerate(POINTS, start=1):
            tuning = {
                "range": 0,
                "study_id": STUDY,
                "trial_number": k - 1,
                "space_digest": self.space.digest,
                "params": params,
                "resumed": False,
                "sampler": "tpe",
                "seed": SEED,
                "direction": "maximize",
                "parallelism": 1,
            }
            self.add(
                "proposal",
                proposal=k,
                source="optuna",
                call=None,
                action="propose",
                reason="",
                hypothesis={},
                tuning=tuning,
            )
            self.go("checking", proposal=k, search_point=True)
            if outcome == "refused":
                self.add("proposal_refused", proposal=k, refusals=[{"code": "already_tested", "detail": "x"}])
                self.add(
                    "tuning_trial",
                    proposal=k,
                    trial=None,
                    record=self.record(k - 1, params, outcome, None),
                    workflow=None,
                )
                self.go("proposing", proposal=k, refused=True)
                continue
            if outcome == "open":
                break
            if outcome == "cancelled":
                self.add(
                    "tuning_trial",
                    proposal=k,
                    trial=None,
                    record=self.record(k - 1, params, outcome, None),
                    workflow=None,
                )
                self.go("proposing", proposal=k)
                continue
            trial += 1
            self.add(
                "trial_admitted", trial=trial, proposal=k, params={}, params_digest=DIGEST, tuning=tuning
            )
            self.add("attempt_reserved", trial=trial, attempt=1, reservation="res-x", amounts={"trials": 1.0})
            self.go("running", trial=trial)
            self.add("trial_started", trial=trial, attempt=1)
            if outcome == "failed":
                self.add("trial_failed", trial=trial, failure_class="implementation_bug")
                self.add(
                    "tuning_trial",
                    proposal=k,
                    trial=trial,
                    record=self.record(k - 1, params, outcome, None),
                    workflow=None,
                )
                self.go("proposing", trial=trial)
                continue
            self.add(
                "trial_result",
                trial=trial,
                attempt=1,
                ok=True,
                outputs={"predictions": {"ref": "p", "digest": DIGEST}},
            )
            self.go("comparing", trial=trial)
            low = 0.01 if outcome == "adopted" else -0.02
            self.add(
                "decision",
                trial=trial,
                outcome=outcome,
                metric={
                    "name": "average_precision",
                    "value": value,
                    "low": float(value or 0) - 0.05,
                    "high": float(value or 0) + 0.05,
                    "rows": 100,
                },
                delta={"low": low, "high": 0.2, "value": 0.1},
            )
            self.add(
                "tuning_trial",
                proposal=k,
                trial=trial,
                record=self.record(k - 1, params, outcome, value),
                workflow=None,
            )
            self.go("proposing", trial=trial, outcome=outcome)
            if mid_hook is not None and k == 2:
                mid_hook()
        detail: dict[str, Any] = {
            "reason": "trial_cap",
            "outcome": "candidate_frozen",
            "stop_rule": {"used": 3, "limit": 3},
        }
        if frozen_ref is not None:
            detail |= {"frozen_ref": frozen_ref[0], "frozen_digest": frozen_ref[1]}
            self.go("frozen", **detail)
        else:
            self.go("halted", reason="trial_cap")


def write_frozen(
    toy: ToyProject,
    loop_id: str,
    *,
    trial_number: int = 4,
    searched: int = 6,
    run_id: str | None = None,
) -> tuple[str, str]:
    """A frozen.json as the controller writes it for a search loop (its `search` block)."""
    doc = {
        "schema_version": "factory.experiment.frozen/v1",
        "search": {
            "study_id": STUDY,
            "trial_number": trial_number,
            "seed": SEED,
            "sampler": "tpe",
            "trials_searched": searched,
            "dev_value_is_optimistic_after_selection": True,
        },
    }
    if run_id is not None:  # the trial output the controller copies into the frozen record
        doc["evidence"] = {"run": {"mlflow_run_id": run_id, "trial_key": "tk-" + loop_id}}
    data = canonical_bytes(doc)
    p = toy.paths.factory / "experiments" / loop_id / "frozen.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return p.relative_to(toy.paths.factory).as_posix(), digest_bytes(data)


def searched_report(toy: ToyProject, *, reproduce_it: bool = False) -> tuple[rpt.SearchReport, str]:
    toy.paths.ensure()
    with Ledger(toy.paths.control_db) as led:
        loop = Loop(led)
        ref = write_frozen(toy, loop.view.loop_id)
        loop.run(frozen_ref=ref)
        lid = loop.view.loop_id
        return rpt.report_for_loop(toy.paths, led, lid, reproduce_it=reproduce_it, seeds=loop.exp.seeds), lid


def table_rows(text: str, first_cell: str) -> list[list[str]]:
    out = []
    for line in text.splitlines():
        if line.startswith("|") and not line.startswith("|---"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if cells and cells[0] == first_cell:
                out.append(cells)
    return out


def section(card: str, heading: str) -> str:
    start = card.index(f"## {heading}")
    nxt = card.find("\n## ", start + 3)
    return card[start : nxt if nxt != -1 else len(card)]


# ------------------------------------------------------------------ the report's own facts


def test_report_counts_every_point_once_and_separates_the_outcomes(
    frozen: tuple[ToyProject, FrozenCandidate],
) -> None:
    toy, _fc = frozen
    r, lid = searched_report(toy)
    c = r.counts
    assert {k: getattr(c, k) for k in EXPECT} == EXPECT
    assert c.consistent and c.sync_failed == 0 and c.range_proposals_refused == 0
    # each point has exactly one outcome, in the order they were asked
    assert [t.outcome for t in r.trials] == [
        "complete",
        "complete",
        "failed",
        "refused",
        "complete",
        "cancelled",
        "open",
    ]
    assert [t.study_trial for t in r.trials] == list(range(7))
    assert [t.dev_value for t in r.trials] == [0.41, 0.38, None, None, 0.45, None, None]
    assert [t.reason for t in r.trials if t.outcome == "refused"] == ["refused_already_tested"]
    # the adopted-incumbent chain: the measured start, then the adopted trials
    assert [(s.trial, s.kind, s.dev_value) for s in r.chain] == [
        (0, "start", 0.30),
        (1, "adopted", 0.41),
        (4, "adopted", 0.45),
    ]
    assert [t.in_chain for t in r.trials] == [True, False, False, False, True, False, False]
    assert (r.selection.trial, r.selection.study_trial, r.selection.dev_value) == (4, 4, 0.45)
    assert r.selection.best_dev_value_any_trial == 0.45 and r.selection.direction == "maximize"
    # provenance: sampler, seed, contract digests, the space and the study
    p = r.provenance
    assert (p.sampler, p.seed, p.pruner, p.parallelism, p.study_cap) == ("tpe", SEED, "none", 1, 6)
    assert p.study_ids == [STUDY] and p.space_digests == [space_of_anomaly()[1].digest]
    assert p.contracts == {
        "business_contract": DIGEST,
        "data_contract": DIGEST,
        "evaluation_contract": DIGEST,
    }
    assert r.loop == lid and r.request == REQUEST and r.case == "anomaly_demo"
    assert r.loop_state == "frozen" and r.stop_outcome == "candidate_frozen"
    assert r.stop_rule == {"used": 3, "limit": 3}
    assert [rg.ranges for rg in r.ranges] == [RANGES] and r.ranges[0].points == 7
    # the frozen record agrees with the ledger (digest of the file, trial, seed, number of searched trials)
    assert r.frozen is not None and r.frozen.digest_verified is True and r.frozen.search_block_agrees is True
    # the report has a stable identity and says what it did not measure
    assert r.digest == r.model_copy().digest and r.reproduction is None and r.study_check is None
    assert r.optimism == OPT and "楽観的" in r.optimism_ja


def test_a_frozen_record_that_does_not_match_the_ledger_is_reported_as_such(
    frozen: tuple[ToyProject, FrozenCandidate],
) -> None:
    toy, _fc = frozen
    toy.paths.ensure()
    with Ledger(toy.paths.control_db) as led:
        loop = Loop(led)
        ref, digest = write_frozen(toy, loop.view.loop_id, trial_number=1)  # not the selected trial
        loop.run(frozen_ref=(ref, digest))
        r = rpt.report_for_loop(toy.paths, led, loop.view.loop_id)
        assert (
            r.frozen is not None
            and r.frozen.digest_verified is True
            and r.frozen.search_block_agrees is False
        )
        (toy.paths.factory / ref).write_bytes(b"{}")  # the file no longer has the recorded digest
        r2 = rpt.report_for_loop(toy.paths, led, loop.view.loop_id)
        assert r2.frozen is not None and r2.frozen.digest_verified is False


def test_a_loop_that_is_not_a_search_has_no_search_report(frozen: tuple[ToyProject, FrozenCandidate]) -> None:
    toy, _fc = frozen
    toy.paths.ensure()
    with Ledger(toy.paths.control_db) as led:
        view = store.create(
            led, "req-plain", actor="t", generation=1, detail={"case": "anomaly_demo", "tuning": None}
        )
        with pytest.raises(ValueError, match="not a search loop"):
            rpt.build_search_report(view)


# ------------------------------------------------------------------ S1: the Model Card


def test_card_states_the_search_and_marks_every_dev_value_optimistic(
    frozen: tuple[ToyProject, FrozenCandidate],
) -> None:
    toy, fc = frozen
    r, _lid = searched_report(toy)
    ev = collect_evidence(toy.paths, fc.digest, toy.tracking, search=r)
    card = render_model_card(ev)
    sec = section(card, "Parameter search (dev values are optimistic)")

    # the required statement, in both languages, before any value
    assert OPT in sec and "探索で選んだ値であり楽観的" in sec
    assert sec.index(OPT) < sec.index("| point |")
    assert "not a measured improvement" in sec and "separate, single-use evaluation" in sec

    # counts, as built from the events (not read back from the report)
    def cell(label: str) -> str:
        rows = table_rows(sec, label)
        assert len(rows) == 1, label
        return rows[0][1]

    assert cell("points asked from the study") == "7"
    assert cell("points run (one pipeline workflow each)") == "4"
    assert cell("complete (a dev value was told)") == "3"
    assert cell("failed / cancelled") == "1 / 1"
    assert cell("refused by the scope check (nothing ran)") == "1"
    assert cell("still open / sync failed") == "1 / 0"
    assert cell("looks at the dev split") == "4"
    assert cell("sampler / seed") == f"`tpe` / {SEED}"
    assert cell("pruner / parallelism") == "`none` / 1"
    assert cell("study cap (profile trial budget)") == "6"
    assert cell("stop reason (controller rule)") == "`trial_cap` / outcome `candidate_frozen`"
    assert f"`{STUDY}`" in cell("studies") and f"`{r.provenance.space_digests[0]}`" in cell("search spaces")

    # the searched ranges
    rows = {row[1]: row for row in table_rows(sec, "0")}
    for path, rg in RANGES.items():
        assert rows[f"`{path}`"][2] == f"{rg['low']!r} to {rg['high']!r}"  # type: ignore[index]

    # every row that shows a dev value says OPTIMISTIC in the same row; none is shown bare
    point_rows = [x for x in sec.splitlines() if x.startswith("| ") and "`complete`" in x]
    assert len(point_rows) == 3
    for line in point_rows:
        assert "OPTIMISTIC (selected on dev)" in line
    values = {"0.41", "0.38", "0.45"}
    for line in sec.splitlines():
        if line.startswith("|") and any(f"| {v} |" in line for v in values):
            assert "OPTIMISTIC" in line, line
    # points that have no value say so, and are listed by outcome
    for outcome in (
        "failed (implementation_bug)",
        "refused (refused_already_tested)",
        "cancelled (not_run)",
        "open",
    ):
        row = next(x for x in sec.splitlines() if f"`{outcome}`" in x)
        assert "no dev value" in row

    # the chain and the selected trial
    chain = {row[0]: row for row in table_rows(sec, "1") + table_rows(sec, "4") if "`adopted`" in row[1]}
    assert chain["1"][2] == "0.41" and chain["4"][2] == "0.45"
    assert all("OPTIMISTIC" in row[-1] for row in chain.values())
    assert "measured before the search" in next(x for x in sec.splitlines() if "`start`" in x)
    sel = table_rows(sec, "loop trial / study trial")[0][1]
    assert sel == "4 / 4"
    for label in (
        "dev value of the selected trial (`average_precision`)",
        "best dev value among all complete trials",
    ):
        (selected_row,) = table_rows(sec, label)
        assert selected_row[1] == "0.45" and selected_row[2] == OPT
    assert "Selection rule:" in sec and "adopted-incumbent chain" in sec

    # reproduction is not claimed when it was not measured
    assert "Measured reproduction: **not measured**" in sec
    assert "**match**" not in sec and "**mismatch**" not in sec
    # the link to the candidate is stated as a limit, not as a fact the manifest carries
    assert "request id" in sec and "no study reference" in sec
    assert code_span(r.digest) in sec


def code_span(text: str) -> str:
    return f"`{text}`"


def test_numbers_of_the_search_section_are_only_in_tables(frozen: tuple[ToyProject, FrozenCandidate]) -> None:
    toy, fc = frozen
    r, _lid = searched_report(toy)
    sec = section(
        render_model_card(collect_evidence(toy.paths, fc.digest, toy.tracking, search=r)),
        "Parameter search (dev values are optimistic)",
    )
    number = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?:e-?\d+)?(?![\w.])")
    for line in sec.splitlines():
        if not line.startswith("|"):
            assert not number.findall(re.sub(r"`[^`]*`", "", line)), line


def test_card_has_no_raw_data_only_params_aggregates_counts_and_digests(
    frozen: tuple[ToyProject, FrozenCandidate],
) -> None:
    toy, fc = frozen
    r, _lid = searched_report(toy)
    text = json.dumps(r.model_dump(mode="json")) + render_model_card(
        collect_evidence(toy.paths, fc.digest, toy.tracking, search=r)
    )
    for forbidden in ("row_id", "y_true", ".parquet", "prompt", "text_of"):
        assert forbidden not in text
    # the report model has no field that could hold a row, a text or a prediction payload
    leaves = {k for k in r.model_dump(mode="json")}
    assert leaves == set(rpt.SearchReport.model_fields)
    assert leaves >= {"provenance", "ranges", "counts", "trials", "chain", "selection", "reproduction"}
    # no field of the report (at any depth) is named like a payload
    names = set(re.findall(r'"([a-z_]+)":', json.dumps(r.model_dump(mode="json"))))
    assert not names & {"rows", "texts", "labels", "y_true", "y_pred", "scores", "payload", "row_ids"}
    for t in r.trials:
        assert set(t.params) <= set(RANGES) and all(
            isinstance(v, int | float | str | bool) for v in t.params.values()
        )


def test_a_search_report_that_does_not_belong_to_the_candidate_is_refused(
    frozen: tuple[ToyProject, FrozenCandidate],
) -> None:
    toy, fc = frozen
    r, _lid = searched_report(toy)
    ev = collect_evidence(toy.paths, fc.digest, toy.tracking, search=r)
    with pytest.raises(CardError, match="another improvement request"):
        render_model_card(replace(ev, search=r.model_copy(update={"request": "req-other"})))
    with pytest.raises(CardError, match="froze no candidate"):
        render_model_card(replace(ev, search=r.model_copy(update={"loop_state": "halted"})))
    with pytest.raises(CardError, match="search report is for case"):
        render_model_card(replace(ev, search=r.model_copy(update={"case": "fraud_demo"})))


def test_card_says_when_the_reproduction_is_a_mismatch_and_not_a_success(
    frozen: tuple[ToyProject, FrozenCandidate],
) -> None:
    toy, fc = frozen
    r, _lid = searched_report(toy, reproduce_it=True)
    # the synthetic points were not drawn by the sampler: re-asking them from the recorded history gives other
    # points. That is a mismatch, and the card shows it as one
    assert r.reproduction is not None and r.reproduction.status == "mismatch"
    sec = section(
        render_model_card(collect_evidence(toy.paths, fc.digest, toy.tracking, search=r)),
        "Parameter search (dev values are optimistic)",
    )
    row = next(x for x in sec.splitlines() if x.startswith("| `anomaly.") and "**" in x)
    assert "**mismatch**" in row and "**match**" not in row
    assert "A reproduction that is not a match is not a success" in sec


# ------------------------------------------------------------------ S3: acceptance vs search, separately


def test_acceptance_part_shows_search_trials_and_holdout_use_as_separate_counts(
    frozen: tuple[ToyProject, FrozenCandidate],
) -> None:
    toy, fc = frozen
    toy.paths.ensure()
    scope = f"request:{REQUEST}"
    with Ledger(toy.paths.control_db) as led:
        budget = Budget(led)
        budget.set_limits(scope, {"trials": 6.0}, source="test")
        loop = Loop(led)
        ref = write_frozen(toy, loop.view.loop_id)
        for n in range(4):  # the four trials the loop ran reserved one trial each
            budget.reserve([scope], {"trials": 1.0}, key=f"{loop.view.loop_id}:t{n}", actor="test")
        loop.run(frozen_ref=ref)
        r0 = rpt.report_for_loop(toy.paths, led, loop.view.loop_id)
        time.sleep(0.02)
        intake = Intake(led)
        intake.admit(
            candidate=fc.digest,
            evaluation_contract=digest_json({"c": 1}),
            case="anomaly_demo",
            request_id=REQUEST,
            holdout=HOLDOUT,
            baseline=None,
            evaluator=DIGEST,
            inputs={},
            actor="test",
        )
        r1 = rpt.report_for_loop(toy.paths, led, loop.view.loop_id)

    # before any acceptance evaluation: four search trials, no holdout use
    a0 = r0.acceptance
    assert a0 is not None and a0.request_trials_consumed_all_loops == 4.0 and a0.loops_on_this_dev_split == 1
    assert (a0.request_evaluations, a0.holdout_uses, a0.evaluations_admitted_during_loop) == (0, {}, 0)
    # one acceptance evaluation changes the holdout count and not the search count (they are independent)
    a1 = r1.acceptance
    assert a1 is not None and a1.request_trials_consumed_all_loops == 4.0
    assert (a1.request_evaluations, a1.holdout_uses) == (1, {HOLDOUT: 1})
    assert (
        a1.evaluations_admitted_during_loop == 0
    )  # the evaluation came after the loop ended: the search took none
    assert (a1.request_cap, a1.holdout_cap) == (REQUEST_CAP, HOLDOUT_CAP) == (2, 10)
    assert a1.candidates_evaluated == [fc.digest]

    for rep, evals, holdout_n in ((r0, 0, None), (r1, 1, 1)):
        ev = collect_evidence(toy.paths, fc.digest, toy.tracking, search=rep)
        card = render_model_card(ev)
        acc = section(card, "Acceptance evaluation")
        # the two counts are different rows of one table, each with its source; neither is a sum
        trials = table_rows(acc, "trials consumed by the request, ALL its loops (dev trial budget)")
        assert [row[1:] for row in trials] == [["4.0", "ledger budget"]]
        loops = table_rows(acc, "loops of this request on the same dev split")
        assert [row[1:] for row in loops] == [["1", "ledger events"]]
        asked = table_rows(acc, "points asked from the study")
        assert [row[1] for row in asked] == ["7"]
        req = table_rows(acc, "acceptance evaluations of this request (cap)")
        assert [row[1:] for row in req] == [[f"{evals} (2)", "acceptance intake"]]
        hold = table_rows(acc, "evaluations of each holdout, all candidates (cap)")
        assert len(hold) == 1 and hold[0][2] == "acceptance intake"
        assert hold[0][1] == (f"`{HOLDOUT}`: {holdout_n} (10)" if holdout_n else "**none** (10)")
        assert table_rows(acc, "evaluations of this request admitted while the search loop ran")[0][1] == "0"
        assert "never added together" in acc and "separate, single-use evaluation" in acc
        assert "The search consumes no holdout evaluation: it reads dev data only." in acc
        assert "repeated loops compound the selection bias" in acc
        # no cell is the sum of the two counts
        assert f"| {4 + evals} |" not in acc

    # with an acceptance evaluation attached, the same table sits inside the evaluated branch
    report = evaluation_report(toy, fc)
    attach_evidence(toy.paths, report)
    ev = collect_evidence(toy.paths, fc.digest, toy.tracking, evaluation=report, search=r1)
    acc = section(render_model_card(ev), "Acceptance evaluation")
    assert "Verdict: **inconclusive**" in acc and "trials consumed by the request" in acc
    assert acc.index("Verdict:") < acc.index("trials consumed by the request")
    # the Q04 case card says the dev values are not the outcome, in its own words
    case_card = render_case_model_card(ev)
    assert "探索で選んだ値であり楽観的" in section(case_card, "採否と現状（Q04）")
    assert "別の数であり" in section(case_card, "採否と現状（Q04）")


def test_an_evaluation_admitted_while_the_search_ran_is_visible(
    frozen: tuple[ToyProject, FrozenCandidate],
) -> None:
    """The detector for a search that used holdout: an intake row of the request inside the loop's span."""
    toy, fc = frozen
    toy.paths.ensure()

    with Ledger(toy.paths.control_db) as led:
        loop = Loop(led)

        def admit_midway() -> None:
            Intake(led).admit(
                candidate=fc.digest,
                evaluation_contract=digest_json({"c": 2}),
                case="anomaly_demo",
                request_id=REQUEST,
                holdout=HOLDOUT,
                baseline=None,
                evaluator=DIGEST,
                inputs={},
                actor="test",
            )

        loop.run(mid_hook=admit_midway)
        r = rpt.report_for_loop(toy.paths, led, loop.view.loop_id)
    assert r.acceptance is not None and r.acceptance.evaluations_admitted_during_loop == 1


# ------------------------------------------------------------------ the card of a candidate no search made


def _cards(toy: ToyProject, fc: FrozenCandidate, **kw: Any) -> tuple[str, str, str]:
    plain = render_model_card(collect_evidence(toy.paths, fc.digest, toy.tracking, **kw))
    report = evaluation_report(toy, fc)
    attach_evidence(toy.paths, report)
    ev = collect_evidence(toy.paths, fc.digest, toy.tracking, evaluation=report, **kw)
    return plain, render_model_card(ev), render_case_model_card(ev)


def test_a_candidate_no_search_made_gets_the_card_it_got_before_byte_for_byte(
    golden_environment: None, frozen: tuple[ToyProject, FrozenCandidate]
) -> None:
    toy, fc = frozen
    # no ledger at all (the M5 situation): the three cards are the ones the code produced before N03
    assert not toy.paths.control_db.exists()
    plain, with_eval, case_card = _cards(toy, fc)
    assert (sha(plain), sha(with_eval), sha(case_card)) == (
        GOLDEN_PLAIN,
        GOLDEN_WITH_EVALUATION,
        GOLDEN_CASE_CARD,
    )
    # nothing about a search leaks into them
    for text in (plain, with_eval, case_card):
        assert "Parameter search" not in text and "OPTIMISTIC" not in text and "探索" not in text
    # explicit None is the same card
    assert tuple(sha(x) for x in _cards(toy, fc, search=None)) == (
        GOLDEN_PLAIN,
        GOLDEN_WITH_EVALUATION,
        GOLDEN_CASE_CARD,
    )

    # a ledger exists, with a loop that is not a search, and a search of ANOTHER request: still the same cards
    toy.paths.ensure()
    with Ledger(toy.paths.control_db) as led:
        store.create(led, REQUEST, actor="t", generation=1, detail={"case": "anomaly_demo", "tuning": None})
        other = Loop(led, request="req-other")
        other.run(frozen_ref=write_frozen(toy, other.view.loop_id))
    assert tuple(sha(x) for x in _cards(toy, fc)) == (GOLDEN_PLAIN, GOLDEN_WITH_EVALUATION, GOLDEN_CASE_CARD)


def test_a_search_that_froze_nothing_is_not_attached_but_the_card_says_a_search_exists(
    frozen: tuple[ToyProject, FrozenCandidate],
) -> None:
    toy, fc = frozen
    toy.paths.ensure()
    with Ledger(toy.paths.control_db) as led:
        loop = Loop(led)
        loop.run()  # halted: a search that froze nothing is not this candidate's search
    ev = collect_evidence(toy.paths, fc.digest, toy.tracking)
    assert ev.search is None and ev.search_link is not None and ev.search_link.basis == "not_tied"
    assert (ev.search_link.search_loops, ev.search_link.frozen_loops) == (1, 0)
    card = render_model_card(ev)
    assert "## Parameter search (not tied to this candidate)" in card
    assert "may not be the product of that search" in card and "Nothing of the search is attached" in card


def test_auto_discovery_adds_the_section_when_the_request_froze_a_search(tmp_path: Path) -> None:
    toy = build_toy_project(tmp_path, model="npz")
    fc = freeze(toy.paths, toy.inputs, toy.tracking)
    toy.paths.ensure()
    with Ledger(toy.paths.control_db) as led:
        loop = Loop(led)
        loop.run(frozen_ref=write_frozen(toy, loop.view.loop_id))
    ev = collect_evidence(toy.paths, fc.digest, toy.tracking)
    assert ev.search is not None and ev.search.loop == "exploop-req-toy-1-1"
    assert "## Parameter search (dev values are optimistic)" in render_model_card(ev)
    # explicit None switches it off
    assert collect_evidence(toy.paths, fc.digest, toy.tracking, search=None).search is None


def test_a_ledger_that_cannot_be_read_stops_the_card_instead_of_dropping_the_notice(
    frozen: tuple[ToyProject, FrozenCandidate],
) -> None:
    toy, fc = frozen
    toy.paths.ensure()
    toy.paths.control_db.write_bytes(b"this is not an sqlite database" * 20)
    with pytest.raises(CardError, match="cannot be read"):
        collect_evidence(toy.paths, fc.digest, toy.tracking)
    # a candidate no search made says so explicitly and gets its card
    assert collect_evidence(toy.paths, fc.digest, toy.tracking, search=None).search is None


# ------------------------------------------------------------------ review round: labels, links, history


def dev_value_cells(ev: Any) -> set[str]:
    """Every dev value the card can show, as the card writes it: the run's metrics and the search's values."""
    out = {f"{v!r}" for v in ev.run_info.metrics.values()}
    if ev.search is not None:
        r = ev.search
        out |= {f"{t.dev_value!r}" for t in r.trials if t.dev_value is not None}
        out |= {f"{s.dev_value!r}" for s in r.chain if s.dev_value is not None}
    return out


def lines_with_dev_values(card: str, cells: set[str]) -> list[str]:
    hits = []
    for line in card.splitlines():
        if line.startswith("|") and not line.startswith("|---"):
            row = {c.strip() for c in line.strip().strip("|").split("|")}
            if row & cells:
                hits.append(line)
    return hits


def test_every_dev_value_in_the_whole_card_carries_the_optimism_label(
    frozen: tuple[ToyProject, FrozenCandidate],
) -> None:
    toy, fc = frozen
    r, _lid = searched_report(toy)
    ev = collect_evidence(toy.paths, fc.digest, toy.tracking, search=r)
    cells = dev_value_cells(ev)
    assert len(ev.run_info.metrics) >= 1 and "0.45" in cells
    card = render_model_card(ev)
    hits = lines_with_dev_values(card, cells)
    # the run's own dev metrics (Development metrics), the trials, the chain and the selection are all found
    assert len(hits) >= len(ev.run_info.metrics) + 3 + 3 + 2
    for line in hits:
        assert "OPTIMISTIC" in line, line
    dev = section(card, "Development metrics")
    assert "**These dev values are OPTIMISTIC" in dev and "see Parameter search" in dev
    for name in ev.run_info.metrics:
        (row,) = table_rows(dev, f"`{name}`")
        assert "OPTIMISTIC (selected on dev; not generalisation evidence); see Parameter search" in row[2]
    # acceptance metrics (the evaluator's) are not dev values and are not labelled by this rule
    evaluated = collect_evidence(
        toy.paths, fc.digest, toy.tracking, evaluation=evaluation_report(toy, fc), search=r
    )
    assert not [
        x for x in lines_with_dev_values(render_model_card(evaluated), cells) if "OPTIMISTIC" not in x
    ]


def test_a_card_without_a_search_keeps_its_unlabelled_development_table(
    frozen: tuple[ToyProject, FrozenCandidate],
) -> None:
    toy, fc = frozen
    card = render_model_card(collect_evidence(toy.paths, fc.digest, toy.tracking))
    assert "| metric | value |\n" in card and "OPTIMISTIC" not in card


def test_the_link_to_a_search_is_stated_as_proven_only_when_the_frozen_record_names_the_run(
    frozen: tuple[ToyProject, FrozenCandidate],
) -> None:
    toy, fc = frozen
    toy.paths.ensure()
    run_id = fc.manifest.run.mlflow_run_id
    with Ledger(toy.paths.control_db) as led:
        loop = Loop(led)
        loop.run(frozen_ref=write_frozen(toy, loop.view.loop_id, run_id=run_id))
    ev = collect_evidence(toy.paths, fc.digest, toy.tracking)
    assert ev.search is not None and ev.search_link is not None and ev.search_link.basis == "run"
    assert ev.search.frozen is not None and ev.search.frozen.mlflow_run_id == run_id
    card = render_model_card(ev)
    assert "so this candidate is the product of this loop" in card
    assert "**not proven**" not in card and "| link of the candidate to this search | `run` |" in card


def test_the_only_frozen_loop_is_context_and_is_worded_as_not_proven(
    frozen: tuple[ToyProject, FrozenCandidate],
) -> None:
    toy, fc = frozen
    toy.paths.ensure()
    with Ledger(toy.paths.control_db) as led:
        loop = Loop(led)
        loop.run(frozen_ref=write_frozen(toy, loop.view.loop_id))  # its frozen record names no run
        # a non-search loop of the same request does not count as a search
        store.create(led, REQUEST, actor="t", generation=2, detail={"case": "anomaly_demo", "tuning": None})
    ev = collect_evidence(toy.paths, fc.digest, toy.tracking)
    assert ev.search is not None and ev.search_link is not None
    assert ev.search_link.basis == "only_frozen_loop" and (
        ev.search_link.search_loops,
        ev.search_link.frozen_loops,
    ) == (1, 1)
    card = render_model_card(ev)
    assert "**not proven**" in card and "may not be the product of this search" in card
    assert "so this candidate is the product" not in card
    assert "| link of the candidate to this search | `only_frozen_loop` |" in card
    # an explicitly supplied report is worded as supplied, not as a fact
    supplied = render_model_card(collect_evidence(toy.paths, fc.digest, toy.tracking, search=ev.search))
    assert "supplied by the caller" in supplied and "so this candidate is the product" not in supplied


def test_several_frozen_loops_or_another_run_attach_nothing_and_the_card_says_so(
    frozen: tuple[ToyProject, FrozenCandidate],
) -> None:
    toy, fc = frozen
    toy.paths.ensure()
    run_id = fc.manifest.run.mlflow_run_id
    with Ledger(toy.paths.control_db) as led:
        first = Loop(led, generation=1)
        first.run(frozen_ref=write_frozen(toy, first.view.loop_id, run_id="mlrun-other-1"))
    # one frozen loop whose frozen record names ANOTHER run: it is not this candidate's search
    ev = collect_evidence(toy.paths, fc.digest, toy.tracking)
    assert ev.search is None and ev.search_link is not None and ev.search_link.basis == "not_tied"
    assert "names another run" in ev.search_link.note
    with Ledger(toy.paths.control_db) as led:
        second = Loop(led, generation=2)
        second.run(frozen_ref=write_frozen(toy, second.view.loop_id, run_id="mlrun-other-2"))
    # two frozen loops, neither names the run
    ev = collect_evidence(toy.paths, fc.digest, toy.tracking)
    assert ev.search is None and ev.search_link is not None and ev.search_link.basis == "not_tied"
    assert (ev.search_link.search_loops, ev.search_link.frozen_loops) == (2, 2)
    card = render_model_card(ev)
    assert "## Parameter search (not tied to this candidate)" in card
    assert "cannot be tied to it" in card and "may not be the product of that search" in card
    assert "Nothing of the search is attached" in card and "| of them frozen a candidate | 2 |" in card
    assert "## Parameter search (dev values are optimistic)" not in card
    # its dev values are still marked, conditionally
    dev = section(card, "Development metrics")
    assert "possibly OPTIMISTIC" in dev
    for name in ev.run_info.metrics:
        (row,) = table_rows(dev, f"`{name}`")
        assert "possibly OPTIMISTIC" in row[2]
    # the Q04 case card says the same in its words
    assert "結び付けられない" in render_case_model_card(ev)
    # when a third loop's frozen record DOES name the run, that one is attached as a real link
    with Ledger(toy.paths.control_db) as led:
        third = Loop(led, generation=3)
        third.run(frozen_ref=write_frozen(toy, third.view.loop_id, run_id=run_id))
    ev = collect_evidence(toy.paths, fc.digest, toy.tracking)
    assert ev.search is not None and ev.search.loop == "exploop-req-toy-1-3"
    assert ev.search_link is not None and ev.search_link.basis == "run"
    assert (ev.search_link.search_loops, ev.search_link.frozen_loops) == (3, 3)


# -------------------- reproduction: the history must be whole


def genuine_history(
    tmp_path: Path, n: int = 5
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int, Any]:
    """A genuine history of `n` points: asked from a real `TuningStudy` (standard profile) and told values."""
    from mlops_factory.paths import FactoryPaths
    from mlops_factory.tuning import result as result_mod
    from mlops_factory.tuning.study import TuningStudy

    d = REPO / "contracts" / "cases" / "anomaly_demo"
    exp, ev, data = (load_document(d / f"{x}.yaml") for x in ("experiment.v2", "evaluation", "data"))
    space = build_space("anomaly_demo", "iforest", exp, forbidden_columns=data.forbidden_features)  # type: ignore[arg-type]
    values = [0.3, 0.5, 0.4, 0.6, 0.2, 0.7, 0.1]
    with TuningStudy.open(
        FactoryPaths(tmp_path / "genuine"),
        experiment=exp,  # type: ignore[arg-type]
        evaluation=ev,  # type: ignore[arg-type]
        data=data,  # type: ignore[arg-type]
        space=space,
        profile="standard",
        request_id="req-genuine",
    ) as study:
        for v in values[:n]:
            a = study.ask()
            study.tell(
                a.number,
                result_mod._mint(
                    case="anomaly_demo",
                    metric=study.metric,
                    direction=study.direction,
                    value=v,
                    rows=1,
                    prediction_digest=DIGEST,
                    split_digest=DIGEST,
                    space_digest=study.space.digest,
                ),
            )
        recs = [r.model_dump(mode="json") for r in study.trial_records()]
        cap = study.cap
    return recs, [x.model_dump(mode="json") for x in space.dimensions], cap, exp


def test_a_truncated_history_is_not_a_match_whatever_prefix_is_given(tmp_path: Path) -> None:
    recs, dims, cap, exp = genuine_history(tmp_path, 5)
    assert len(recs) == 5 and cap >= 5
    space = space_of_anomaly()[1]
    kw: dict[str, Any] = {
        "cap": cap,
        "space_digest": space.digest,
        "case": "anomaly_demo",
        "model": "iforest",
    }
    kw["seeds"] = list(exp.seeds)
    whole = rpt.reproduce_records(recs, dims, asked=5, **kw)
    assert whole.status == "match" and whole.replay_identical is True and whole.space_digest_verified is True
    assert whole.points_asked == 5 and whole.trials == 5
    # every prefix of the genuine history re-asks identically (a prefix of a deterministic sequence is) and is
    # still not a match: the ledger says five points were asked
    for k in range(1, 5):
        cut = rpt.reproduce_records(recs[:k], dims, asked=5, **kw)
        assert cut.status == "not_reproducible", k
        assert cut.replay_identical is True and cut.trials == k
        assert any("history is incomplete" in x and f"{k} records for 5 points" in x for x in cut.reasons)
    # a point asked and never recorded (trailing open points): records of the first five, seven asked
    trailing = rpt.reproduce_records(recs, dims, asked=7, **kw)
    assert trailing.status == "not_reproducible" and "5 records for 7 points" in " ".join(trailing.reasons)
    # without the count the history cannot be shown complete
    none_given = rpt.reproduce_records(recs, dims, asked=None, **kw)
    assert none_given.status == "not_reproducible" and "cannot be shown complete" in " ".join(
        none_given.reasons
    )
    # a trial still running (asked, not told)
    running = {**recs[-1], "state": "running", "value": None, "prediction_digest": None, "split_digest": None}
    r_running = rpt.reproduce_records([*recs[:-1], running], dims, asked=5, **kw)
    assert r_running.status == "not_reproducible" and "still running" in " ".join(r_running.reasons)
    # an unverified space (no seeds) is not a match either, though the replay is identical
    unverified = rpt.reproduce_records(recs, dims, asked=5, **{**kw, "seeds": None})
    assert unverified.status == "not_reproducible" and unverified.replay_identical is True
    assert unverified.space_digest_verified is False and "space digest was not verified" in " ".join(
        unverified.reasons
    )
    # a real difference in the points that exist is a mismatch, whatever else is missing
    forged = [dict(r) for r in recs[:3]]
    forged[1] = {
        **forged[1],
        "params": {k: v + 1 if isinstance(v, int) else 0.5 for k, v in forged[1]["params"].items()},
    }
    assert rpt.reproduce_records(forged, dims, asked=5, **kw).status == "mismatch"


def test_the_ledger_counts_points_asked_so_a_loop_with_a_missing_record_is_not_reproducible(
    frozen: tuple[ToyProject, FrozenCandidate],
) -> None:
    """`reproduce(view)` takes the points asked from the proposal events: the loop's open point (asked, no
    record) and a lost record both make the history incomplete."""
    toy, _fc = frozen
    toy.paths.ensure()
    with Ledger(toy.paths.control_db) as led:
        loop = Loop(led)
        loop.run()
        view = store.fold(led, loop.view.loop_id)
    res = rpt.reproduce(view, seeds=loop.exp.seeds)
    (study,) = res.studies
    assert (
        study.points_asked == 7 and study.trials == 6
    )  # the synthetic points are not sampler points: mismatch wins
    assert res.status == "mismatch"


def test_consistent_is_false_when_two_points_name_the_same_study_trial(
    frozen: tuple[ToyProject, FrozenCandidate],
) -> None:
    toy, _fc = frozen
    r, _lid = searched_report(toy)
    assert r.counts.consistent and r.counts.distinct_study_trials == r.counts.asked == 7
    toy.paths.ensure()
    with Ledger(toy.paths.control_db) as led:
        loop = Loop(led, request="req-dup")
        loop.run()
        view = store.fold(led, loop.view.loop_id)
        # one study trial drawn twice (a duplicated point proposal): distinct trials no longer equal asked
        dup = copy.deepcopy(view.proposals[2])
        view = replace(view, proposals=[*view.proposals, dup])
        rep = rpt.build_search_report(view)
    assert rep.counts.asked == 8 and rep.counts.distinct_study_trials == 7 and rep.counts.consistent is False
    # a record that belongs to another study trial than its proposal names
    with Ledger(toy.paths.control_db) as led:
        view = store.fold(led, loop.view.loop_id)
        tuned = copy.deepcopy(view.tuned)
        tuned[1]["record"]["tuning"]["trial_number"] = 99
        rep = rpt.build_search_report(replace(view, tuned=tuned))
    assert rep.counts.consistent is False


def test_a_match_is_gated_on_the_ledger_chain() -> None:
    ok = rpt.ReproductionResult(status="match", studies=[])
    assert rpt.gate_on_ledger_chain(ok, True).status == "match"
    broken = rpt.gate_on_ledger_chain(ok, False)
    assert broken.status == "not_reproducible" and "hash chain does not verify" in " ".join(broken.reasons)
    unchecked = rpt.gate_on_ledger_chain(ok, None)
    assert unchecked.status == "not_reproducible" and "was not checked" in " ".join(unchecked.reasons)
    for status in ("mismatch", "not_reproducible"):  # other results are not touched
        other = rpt.ReproductionResult(status=status, studies=[], reasons=["x"])  # type: ignore[arg-type]
        assert rpt.gate_on_ledger_chain(other, False) == other


def test_the_selected_trial_is_checked_against_the_frozen_record_on_its_own(
    frozen: tuple[ToyProject, FrozenCandidate],
) -> None:
    toy, _fc = frozen
    toy.paths.ensure()
    with Ledger(toy.paths.control_db) as led:
        loop = Loop(led)
        ref = write_frozen(toy, loop.view.loop_id, trial_number=1, searched=6)  # the wrong study trial
        loop.run(frozen_ref=ref)
        r = rpt.report_for_loop(toy.paths, led, loop.view.loop_id)
    assert (
        r.frozen is not None
        and r.frozen.selected_trial_agrees is False
        and r.frozen.search_block_agrees is False
    )
    r_ok, _ = searched_report(build_toy_project(toy.root.parent / "again", model="npz"))
    assert r_ok.frozen is not None and r_ok.frozen.selected_trial_agrees is True


def test_the_report_text_puts_the_caveat_next_to_the_reproduction_result() -> None:
    r = rpt.ReproductionResult(status="match", studies=[], optuna_version="9.9.9")
    assert "replays the points from the RECORDED dev values" in r.caveat and "does not retrain" in r.caveat
    assert r.optuna_version == "9.9.9"
