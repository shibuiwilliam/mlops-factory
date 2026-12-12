"""N03-S2 (ADR-0069 section 6): the reproduction of a search is measured, and a mismatch is not a success.

The projects are temporary anomaly projects (`testing.anomaly.make_project`, synthetic readings) with a copy
of the policy files, and the searches are REAL search loops (`ExperimentLoop`, `tuning=True`: the real ledger,
budget, scope check, Optuna study and dev-only objective). Only the pipeline run is a stand-in (`Trainer`:
it writes dev predictions whose quality is a known function of the params the loop rendered, as in the N02
tests), so a search takes seconds. Dev values are checked against average precision computed here from the
stored files, not against the report. Fixture numbers are structure checks, never performance evidence.

S2  `match` only when the whole recorded sequence (points and best trial) is re-asked identically from a
    fresh study; a changed seed or a changed point or value is a `mismatch`; a history that cannot be
    replayed (parallel, space unknown, nothing told) is `not_reproducible`; `tune report` exits 0 only for a
    match (1 mismatch, 2 not reproducible); a report that did not measure it says `not measured`
Nothing here uses the network or reads acceptance data.
"""

from __future__ import annotations

import copy
import json
import os
import shutil
import sqlite3
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil
import pytest
import yaml
from sklearn.metrics import average_precision_score

from mlops_factory.canonical import digest_file, digest_json
from mlops_factory.contracts.contracts import DataContract, EvaluationContract, ExperimentContractV2
from mlops_factory.contracts.registry import load_document
from mlops_factory.control.ledger import Ledger
from mlops_factory.loops.experiment import store, workspace
from mlops_factory.loops.experiment.controller import ExperimentConfig, ExperimentLoop
from mlops_factory.loops.experiment.proposers import DeterministicProposer
from mlops_factory.paths import FactoryPaths
from mlops_factory.pipelines.runner import case_params, render
from mlops_factory.testing import anomaly_demo as ta
from mlops_factory.tuning import report as rpt
from mlops_factory.tuning import result as result_mod
from mlops_factory.tuning.space import build_space
from mlops_factory.tuning.study import TrialRecord, TuningStudy, pickle_free

REPO = Path(__file__).resolve().parents[2]
ROWS = 4000
WEAK = {"n_estimators": 10, "max_samples": 16, "max_features": 0.1}
OPT = "OPTIMISTIC (selected on dev; not generalisation evidence)"

pytestmark = [pytest.mark.timeout(600)]


# -------------------- the stand-in pipeline (as in the N02 tests)


def quality(params: dict[str, Any]) -> float:
    import math

    f = params["train"]["iforest"]
    return float(
        4.0
        * (math.log(f["n_estimators"]) / math.log(1000))
        * (0.5 + 0.5 * f["max_features"])
        * min(1.0, math.log(f["max_samples"]) / math.log(512))
    )


class Trainer:
    def __init__(self, root: Path, *, flat: bool = False) -> None:
        self.flat = flat
        dev = pd.read_parquet(FactoryPaths(root).data / "splits" / "anomaly_demo" / "dev.parquet")
        self.ids = dev["row_id"].astype(str).to_numpy()
        self.y = dev["Machine failure"].to_numpy(float)

    def __call__(self, ws: Path, case: str, **kw: Any) -> workspace.TrialRun:
        log: Path = kw["log"]
        params = yaml.safe_load((ws / "pipelines" / case / "params.yaml").read_text())
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("stand-in trial\n")
        kw["on_start"](os.getpid(), psutil.Process().create_time())
        seed = 7 if self.flat else int(digest_json(params)[7:15], 16)
        score = self.y * (1.0 if self.flat else quality(params)) + np.random.default_rng(seed).normal(
            size=len(self.y)
        )
        w = FactoryPaths(ws).work / case
        (w / "predictions" / "iforest").mkdir(parents=True, exist_ok=True)
        (w / "model" / "iforest").mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"row_id": self.ids, "score": score}).to_parquet(
            w / "predictions" / "iforest" / "dev.parquet"
        )
        key = digest_json(params)
        (w / "model" / "iforest" / "train.json").write_text(
            json.dumps({"mlflow_run_id": "stand-in", "trial_key": key})
        )
        (w / "trial-run.json").write_text(
            json.dumps(
                {
                    "workflow_id": "pipeline-" + key[7:23],
                    "run_id": "run-" + key[7:15],
                    "disposition": "started",
                    "ran": ["train", "predict_dev"],
                    "cache_hits": [],
                    "stage_cache_keys": {"train": key},
                }
            )
        )
        return workspace.TrialRun(0, 0.2, 0.2, ran=["train", "predict_dev"])


def _policy(root: Path) -> None:
    (root / "contracts" / "policy").mkdir(parents=True, exist_ok=True)
    for name in ("budgets.yaml", "operations.yaml"):
        shutil.copy(REPO / "contracts" / "policy" / name, root / "contracts" / "policy" / name)


@pytest.fixture(scope="module")
def base(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = Path(ta.make_project(tmp_path_factory.mktemp("n03-int"), n=ROWS))
    _policy(root)
    return root


def project(base_root: Path, dst: Path, *, iforest: dict[str, Any] | None = WEAK) -> Path:
    shutil.copytree(base_root, dst, symlinks=True)
    if iforest is not None:
        p = case_params("anomaly_demo")
        p["train"]["iforest"] = dict(iforest)
        render(dst, "anomaly_demo", p)
    return dst


def search(root: Path, request: str, *, flat: bool = False) -> dict[str, Any]:
    """A search loop. `flat`: every trial predicts exactly what the incumbent does (none is adopted); that
    loop runs under the standard profile with a large per-range count, so the stall of three ends it."""
    cfg = ExperimentConfig(
        case="anomaly_demo",
        request=request,
        profile="standard" if flat else "lite",
        tuning=True,
        **({"trials_per_range": 8} if flat else {}),
    )
    out: dict[str, Any] = ExperimentLoop(
        root, cfg, DeterministicProposer(), runner=Trainer(root, flat=flat)
    ).run()
    return out


class Run:
    """One finished real search loop with its report (built once per module)."""

    def __init__(self, root: Path, out: dict[str, Any]) -> None:
        self.root, self.out, self.loop = root, out, out["loop"]
        self.paths = FactoryPaths(root)
        d = REPO / "contracts" / "cases" / "anomaly_demo"
        exp = load_document(root / "contracts" / "cases" / "anomaly_demo" / "experiment.v2.yaml")
        ev, data = load_document(d / "evaluation.yaml"), load_document(d / "data.yaml")
        assert isinstance(exp, ExperimentContractV2)
        assert isinstance(ev, EvaluationContract) and isinstance(data, DataContract)
        self.exp, self.ev, self.data = exp, ev, data
        with Ledger(self.paths.control_db) as led:
            self.events = store.events(led, self.loop)
            self.view = store.fold(led, self.loop)
            self.report = rpt.report_for_loop(
                self.paths, led, self.loop, study=True, reproduce_it=True, seeds=exp.seeds
            )

    def of(self, kind: str) -> list[dict[str, Any]]:
        return [e["detail"] for e in self.events if e["kind"] == kind]


@pytest.fixture(scope="module")
def real(base: Path, tmp_path_factory: pytest.TempPathFactory) -> Run:
    root = project(base, tmp_path_factory.mktemp("n03-real") / "proj")
    out = search(root, "req-n03")
    assert out["state"] == "frozen" and out["final"]["reason"] == "trial_cap"
    return Run(root, out)


def independent_ap(root: Path, outputs: dict[str, Any]) -> float:
    dev = pd.read_parquet(FactoryPaths(root).data / "splits" / "anomaly_demo" / "dev.parquet")
    dev = dev.assign(row_id=dev["row_id"].astype(str)).sort_values("row_id")
    stored = outputs["predictions"]
    file = FactoryPaths(root).factory / stored["ref"]
    assert digest_file(file) == stored["digest"]
    pred = pd.read_parquet(file).assign(row_id=lambda d: d["row_id"].astype(str)).set_index("row_id")
    return float(
        average_precision_score(
            dev["Machine failure"].to_numpy(float), pred.loc[dev["row_id"], "score"].to_numpy(float)
        )
    )


def with_records(view: Any, edit: Any) -> Any:
    """A copy of the folded loop whose typed trial records were edited (the ledger is never touched)."""
    tuned = copy.deepcopy(view.tuned)
    for ev in tuned.values():
        edit(ev["record"])
    return replace(view, tuned=tuned)


# ------------------------------------------------------------------ the report of a real search


def test_report_of_a_real_search_equals_the_ledger_and_the_independent_values(real: Run) -> None:
    r = real.report
    results = {d["trial"]: d for d in real.of("trial_result") if d["ok"]}
    assert (r.counts.asked, r.counts.run, r.counts.complete, r.counts.refused) == (3, 3, 3, 0)
    assert (r.counts.failed, r.counts.cancelled, r.counts.open, r.counts.consistent) == (0, 0, 0, True)
    assert r.counts.looks_at_dev == 4  # the baseline and three scored points
    # each dev value is the evaluator's recomputation, equal to average precision computed here from the file
    assert [t.trial for t in r.trials] == [1, 2, 3]
    for t in r.trials:
        assert t.outcome == "complete" and t.reading == OPT
        assert t.dev_value == pytest.approx(independent_ap(real.root, results[t.trial]["outputs"]), rel=1e-9)
    # the points and the study identity are the ones the loop drew
    drawn = [p["tuning"] for p in real.of("proposal") if isinstance(p.get("tuning"), dict)]
    assert [t.params for t in r.trials] == [d["params"] for d in drawn]
    assert [t.study_trial for t in r.trials] == [0, 1, 2]
    assert r.provenance.study_ids == [drawn[0]["study_id"]]
    assert (r.provenance.sampler, r.provenance.seed, r.provenance.parallelism) == (
        "tpe",
        real.exp.seeds[0],
        1,
    )
    assert r.provenance.study_cap == 3 and r.provenance.profile == "lite"
    assert r.provenance.experiment_contract_v2 == digest_file(
        real.root / "contracts" / "cases" / "anomaly_demo" / "experiment.v2.yaml"
    )
    assert r.provenance.space_digests == [real.of("range_admitted")[0]["space_digest"]]
    # the chain and the selection: the controller's adopted-incumbent chain, ending at the frozen candidate
    adopted = [d["trial"] for d in real.of("decision") if d["outcome"] == "adopted"]
    assert [s.trial for s in r.chain] == [0, *adopted] and r.chain[0].kind == "start"
    assert r.selection.trial == adopted[-1] and r.selection.trial == real.out["incumbent_trial"]
    assert r.selection.study_trial == r.selection.trial - 1
    # why it stopped, and what the frozen record says (its digest and its search block agree with the ledger)
    assert (r.loop_state, r.stop_reason, r.stop_outcome) == ("frozen", "trial_cap", "candidate_frozen")
    assert r.frozen is not None and r.frozen.digest_verified is True and r.frozen.search_block_agrees is True
    frozen = json.loads((real.paths.factory / r.frozen.ref).read_text())
    assert frozen["search"]["trial_number"] == r.selection.study_trial
    assert frozen["search"]["trials_searched"] == r.counts.complete
    # the study (a working store) agrees with the ledger's records and holds no pickle
    assert r.study_check is not None and r.study_check.db_exists and r.study_check.pickle_free is True
    assert (r.study_check.compared, r.study_check.agree, r.study_check.disagree, r.study_check.missing) == (
        3,
        3,
        [],
        [],
    )
    assert r.ledger_chain_ok is True
    # search trials and holdout: separate counts; the search took no holdout evaluation
    a = r.acceptance
    assert (
        a is not None and a.request_trials_consumed_all_loops == 3.0 == real.out["budget"]["used"]["trials"]
    )
    assert a.loops_on_this_dev_split == 1
    assert (a.request_evaluations, a.holdout_uses, a.evaluations_admitted_during_loop) == (0, {}, 0)
    with Ledger(real.paths.control_db) as led:
        assert led.conn.execute("SELECT COUNT(*) FROM evaluation_intake").fetchone()[0] == 0


def test_the_report_carries_no_row_text_label_or_prediction_payload(real: Run) -> None:
    dev = pd.read_parquet(real.paths.data / "splits" / "anomaly_demo" / "dev.parquet")
    text = json.dumps(real.report.model_dump(mode="json")) + rpt.render_text(real.report)
    ids = dev["row_id"].astype(str).tolist()[:200]
    assert not [i for i in ids if len(i) > 4 and i in text]
    assert not any(k in text for k in ("Machine failure", "row_id", ".parquet", "y_true"))
    # every dev value in the human text is next to the optimism label
    for line in rpt.render_text(real.report).splitlines():
        if line.strip().startswith(("point ", "trial ", "selected:")) and " dev " in line:
            assert "(OPTIMISTIC)" in line, line
    assert rpt.render_text(real.report).count(OPT) >= 1 and "探索で選んだ値であり楽観的" in rpt.render_text(
        real.report
    )


# ------------------------------------------------------------------ S2: reproduction


def test_reproduction_of_a_real_search_matches_and_rebuilds_the_space_digest(real: Run) -> None:
    rep = real.report.reproduction
    assert rep is not None and rep.status == "match" and rep.reasons == []
    (s,) = rep.studies
    assert s.status == "match" and s.trials == 3 and s.first_mismatch_trial is None
    assert s.space_digest_verified is True  # the rebuilt space has the recorded digest
    assert s.points_asked == 3 and s.replay_identical is True
    best = max(real.report.trials, key=lambda t: t.dev_value if t.dev_value is not None else -1.0)
    assert s.best_trial_recorded == best.study_trial
    assert s.next_point is not None and set(s.next_point) == set(real.report.trials[0].params)


def test_a_fresh_study_given_the_recorded_history_asks_the_same_points(real: Run, tmp_path: Path) -> None:
    """Same seed, same contract, same space, same told values: the points are the same (a sequential search),
    shown with a real `TuningStudy` in another project directory (its own database), and with no pickle."""
    recs = [TrialRecord.model_validate(e["record"]) for e in real.of("tuning_trial")]
    admitted = real.of("range_admitted")[0]
    space = build_space(
        "anomaly_demo",
        "iforest",
        real.exp,
        forbidden_columns=real.data.forbidden_features,
        narrowing=admitted["ranges"],
        paths=list(admitted["ranges"]),
    )
    assert [d.model_dump(mode="json") for d in space.dimensions] == admitted["dimensions"]
    fresh = FactoryPaths(tmp_path / "fresh-project")
    assert not (fresh.factory / "tuning").exists() and fresh.root != real.root
    with TuningStudy.open(
        fresh,
        experiment=real.exp,
        evaluation=real.ev,
        data=real.data,
        space=space,
        profile="lite",
        request_id=real.view.request,
    ) as study:
        asked = []
        for rec in recs:
            a = study.ask()
            asked.append(a.params)
            study.tell(
                a.number,
                result_mod._mint(
                    case="anomaly_demo",
                    metric=study.metric,
                    direction=study.direction,
                    value=rec.value,
                    rows=1,
                    prediction_digest=rec.prediction_digest,
                    split_digest=rec.split_digest,
                    space_digest=study.space.digest,
                ),
            )
        assert asked == [r.params for r in recs]  # the recorded points, re-asked from a fresh database
        assert study.study_id == recs[0].tuning.study_id  # the same study name: contract, space and request
        assert [r.params for r in study.trial_records()] == asked
    assert pickle_free(fresh.factory / "tuning" / "anomaly_demo.db")
    assert not [p for p in fresh.factory.rglob("*") if p.suffix in (".pkl", ".pickle", ".joblib")]
    # the in-memory replay of the report says the same
    assert real.report.reproduction is not None and real.report.reproduction.status == "match"


def test_a_changed_seed_point_or_value_is_a_mismatch_and_never_a_match(real: Run) -> None:
    def status(view: Any, **kw: Any) -> tuple[str, Any]:
        r = rpt.reproduce(view, seeds=kw.get("seeds", real.exp.seeds))
        return r.status, r.studies[0] if r.studies else None

    assert status(real.view)[0] == "match"

    # another seed: the sampler asks other points (the recorded sequence is not that seed's)
    def other_seed(rec: dict[str, Any]) -> None:
        rec["tuning"]["seed"] = rec["tuning"]["seed"] + 1

    st, s = status(with_records(real.view, other_seed))
    assert st == "mismatch" and s.status == "mismatch" and s.first_mismatch_trial is not None
    assert s.reasons and "differs" in s.reasons[0]

    # another point recorded for trial 1: the replay re-asks the sampler's point, not the recorded one
    def other_point(rec: dict[str, Any]) -> None:
        if rec["tuning"]["trial_number"] == 1:
            path = next(iter(rec["params"]))
            rec["params"][path] = rec["params"][path] + 1 if isinstance(rec["params"][path], int) else 0.123

    st, s = status(with_records(real.view, other_point))
    assert st == "mismatch" and s.first_mismatch_trial == 1
    assert s.replay_identical is False

    # a trial recorded as failed that the run told a value: the later points were drawn knowing that value,
    # so the replay (which does not know it) re-asks another point: a mismatch, never a match
    def lose_first(rec: dict[str, Any]) -> None:
        if rec["tuning"]["trial_number"] == 0:
            rec["state"], rec["value"] = "failed", None

    st, s = status(with_records(real.view, lose_first))
    assert st == "mismatch" and s.first_mismatch_trial == 1

    # a different value recorded for trial 1: the point drawn after it is no longer the recorded one
    def other_value(rec: dict[str, Any]) -> None:
        if rec["tuning"]["trial_number"] == 1:
            rec["value"] = 99.0

    st, s = status(with_records(real.view, other_value))
    assert st == "mismatch" and s.first_mismatch_trial == 2
    assert s.reasons and "differs" in s.reasons[0]


def test_the_reproduction_checks_points_given_the_values_and_says_it_does_not_verify_the_values(
    real: Run,
) -> None:
    """Honest limit: the replay is told the recorded dev values. A value that does not change a later point (a
    single told value changes nothing before the sampler has enough history) is not detected by it; the values
    are the evaluator's recomputation (checked in the first test) and the ledger chain's business."""

    def other_first_value(rec: dict[str, Any]) -> None:
        if rec["tuning"]["trial_number"] == 0:
            rec["value"] = 99.0

    r = rpt.reproduce(with_records(real.view, other_first_value), seeds=real.exp.seeds)
    assert r.status == "match"  # the points are the same; the value itself is not what is being reproduced
    assert any("does not verify the values" in x for x in real.report.limitations)
    assert "nothing is retrained" in real.report.reproduction.method  # type: ignore[union-attr]


def test_a_history_that_cannot_be_replayed_is_not_reproducible_and_says_why(real: Run) -> None:
    def parallel(rec: dict[str, Any]) -> None:
        rec["tuning"]["parallelism"] = 2

    r = rpt.reproduce(with_records(real.view, parallel), seeds=real.exp.seeds)
    assert r.status == "not_reproducible" and "did not run sequentially" in " ".join(r.reasons)

    # the wrong contract seeds: the rebuilt space does not have the recorded digest (the space is not the one)
    r = rpt.reproduce(real.view, seeds=[real.exp.seeds[0] + 100])
    assert r.status == "not_reproducible" and "recorded digest" in " ".join(r.reasons)

    # nothing was told: there is nothing to reproduce from
    def nothing_told(rec: dict[str, Any]) -> None:
        rec["state"], rec["value"] = "failed", None

    r = rpt.reproduce(with_records(real.view, nothing_told), seeds=real.exp.seeds)
    assert r.status == "not_reproducible" and "nothing to reproduce" in " ".join(r.reasons)

    # a hole in the trial numbers, an unknown space, a loop with no record
    tuned = {i: e for i, e in real.view.tuned.items() if e["record"]["tuning"]["trial_number"] != 1}
    r = rpt.reproduce(replace(real.view, tuned=tuned), seeds=real.exp.seeds)
    assert r.status == "not_reproducible" and "0..n-1" in " ".join(r.reasons)
    r = rpt.reproduce(replace(real.view, ranges={}), seeds=real.exp.seeds)
    assert r.status == "not_reproducible"
    r = rpt.reproduce(replace(real.view, tuned={}, proposals=[]))
    assert r.status == "not_reproducible" and r.studies == [] and "no trial record" in " ".join(r.reasons)


def test_without_the_seeds_the_replay_runs_but_it_is_not_a_match(real: Run) -> None:
    r = rpt.reproduce(real.view)
    assert r.status == "not_reproducible"
    (s,) = r.studies
    assert s.replay_identical is True and s.space_digest_verified is False
    assert "space digest was not verified" in " ".join(r.reasons)


def test_a_report_that_did_not_measure_the_reproduction_says_so(real: Run) -> None:
    with Ledger(real.paths.control_db) as led:
        plain = rpt.report_for_loop(real.paths, led, real.loop)
    assert plain.reproduction is None and plain.study_check is None
    assert "reproduction: not measured" in rpt.render_text(plain)


# ------------------------------------------------------------------ `tune report` (the command's function)


def test_report_command_exits_zero_only_for_a_match(real: Run) -> None:
    text, code = rpt.report_command(real.root, "req-n03", reproduce_it=True, seeds=real.exp.seeds)
    doc = json.loads(text)
    assert code == 0 and doc["reproduction"]["status"] == "match" and doc["optimism"] == OPT
    assert doc["schema_version"] == "factory.tuning.search_report/v1"
    # the text form leads with the limit
    text, code = rpt.report_command(real.root, "req-n03", fmt="text", reproduce_it=True, seeds=real.exp.seeds)
    assert code == 0 and "READ FIRST" in text and "reproduction: MATCH" in text
    # without explicit seeds the project's own v2 contract supplies them: the space digest is verified
    doc = json.loads(rpt.report_command(real.root, "req-n03", reproduce_it=True)[0])
    assert doc["reproduction"]["status"] == "match"
    assert doc["reproduction"]["studies"][0]["space_digest_verified"] is True
    # not asked: still a report, not measured
    text, code = rpt.report_command(real.root, "req-n03")
    assert code == 0 and json.loads(text)["reproduction"] is None
    # the space cannot be verified with other seeds: the measurement could not be made, exit 2 and no success
    text, code = rpt.report_command(real.root, "req-n03", reproduce_it=True, seeds=[999])
    assert code == 2 and json.loads(text)["reproduction"]["status"] == "not_reproducible"
    # unknown request / loop
    assert rpt.report_command(real.root, "req-nothing")[1] == 1
    assert rpt.report_command(real.root, "req-n03", loop="exploop-req-n03-9")[1] == 1


def test_report_command_exits_one_for_a_mismatch_and_writes_the_report(real: Run, tmp_path: Path) -> None:
    """A ledger whose recorded points were not drawn by the sampler of its seed: a real mismatch."""
    root = tmp_path / "forged"
    shutil.copytree(real.root, root, symlinks=True)
    paths = FactoryPaths(root)
    with Ledger(paths.control_db) as led:
        lid = real.loop
        view = store.fold(led, lid)
        # a second loop of another request, built with the first search's events but other recorded points
        loop = store.create(
            led,
            "req-forged",
            actor="test",
            generation=1,
            detail={**view.created, "request": "req-forged"},
        )
        loop = store.append(led, loop, "range_admitted", "test", detail=real.of("range_admitted")[0])
        for i, (idx, ev) in enumerate(sorted(view.tuned.items())):
            rec = copy.deepcopy(ev["record"])
            rec["params"] = {k: (v + 1 if isinstance(v, int) else 0.5) for k, v in rec["params"].items()}
            tuning = {**real.of("proposal")[idx]["tuning"], "params": rec["params"], "trial_number": i}
            loop = store.append(
                led,
                loop,
                "proposal",
                "test",
                detail={"proposal": i, "source": "optuna", "hypothesis": {}, "tuning": tuning},
            )
            loop = store.append(
                led, loop, "tuning_trial", "test", detail={"proposal": i, "trial": None, "record": rec}
            )
    text, code = rpt.report_command(root, "req-forged", reproduce_it=True, seeds=real.exp.seeds, write=True)
    doc = json.loads(text)
    assert code == 1 and doc["reproduction"]["status"] == "mismatch"
    assert doc["reproduction"]["studies"][0]["first_mismatch_trial"] == 0
    written = paths.reports / "tuning" / "exploop-req-forged-1.json"
    assert json.loads(written.read_text())["reproduction"]["status"] == "mismatch"
    assert (
        "reproduction: MISMATCH"
        in rpt.report_command(root, "req-forged", fmt="text", reproduce_it=True, seeds=real.exp.seeds)[0]
    )


# ------------------------------------------------------------------ a search that ended without a candidate


def test_a_search_that_froze_nothing_is_reported_and_is_not_attached_to_a_card(
    base: Path, tmp_path: Path
) -> None:
    root = project(base, tmp_path / "kept", iforest=None)
    out = search(root, "req-kept", flat=True)  # every point is exactly the incumbent: none is adopted
    assert out["state"] == "kept" and out["final"]["reason"] == "stagnation"
    run = Run(root, out)
    r = run.report
    assert (r.loop_state, r.stop_reason, r.stop_outcome) == ("kept", "stagnation", "incumbent_kept")
    assert r.stop_rule == {"stagnation": 3, "limit": 3}
    assert r.selection.trial is None and r.selection.dev_value is None and r.frozen is None
    assert [s.kind for s in r.chain] == ["start"] and not any(t.in_chain or t.adopted for t in r.trials)
    assert (r.counts.asked, r.counts.run, r.counts.complete) == (3, 3, 3)
    assert r.counts.consistent and r.reproduction is not None and r.reproduction.status == "match"
    # a search that froze no candidate is not the search of any candidate: the card finds nothing to attach
    assert rpt.find_search_report(run.paths, "req-kept") is None
    assert rpt.find_search_report(run.paths, "req-never") is None


def test_every_point_is_accounted_for_once_when_trials_fail_or_are_cancelled(
    base: Path, tmp_path: Path
) -> None:
    root = project(base, tmp_path / "mixed")

    class Flaky(Trainer):
        def __call__(self, ws: Path, case: str, **kw: Any) -> workspace.TrialRun:
            trial = int(kw["log"].name.split("-")[1])
            if trial == 2:  # the second searched trial hits a bug: it fails, and still uses up the cap
                kw["on_start"](os.getpid(), psutil.Process().create_time())
                return workspace.TrialRun(1, 0.1, 0.0, failure_class="implementation_bug")
            return super().__call__(ws, case, **kw)

    cfg = ExperimentConfig(case="anomaly_demo", request="req-flaky", profile="lite", tuning=True)
    out = ExperimentLoop(root, cfg, DeterministicProposer(), runner=Flaky(root)).run()
    run = Run(root, out)
    r = run.report
    assert r.counts.asked == 3 and r.counts.consistent
    assert [t.outcome for t in r.trials] == ["complete", "failed", "complete"]
    assert r.trials[1].reason == "implementation_bug" and r.trials[1].dev_value is None
    assert (r.counts.run, r.counts.complete, r.counts.failed) == (3, 2, 1)
    assert r.counts.looks_at_dev == 3  # the baseline and the two points that produced dev predictions
    # the failed point is in the replayed history (told as failed), and the sequence still reproduces
    assert r.reproduction is not None and r.reproduction.status == "match"
    assert r.acceptance is not None and r.acceptance.request_trials_consumed_all_loops == 3.0


def test_the_study_check_reports_a_missing_study_instead_of_failing(real: Run, tmp_path: Path) -> None:
    root = tmp_path / "no-study"
    shutil.copytree(real.root, root, symlinks=True)
    (FactoryPaths(root).factory / "tuning" / "anomaly_demo.db").unlink()
    with Ledger(FactoryPaths(root).control_db) as led:
        r = rpt.report_for_loop(
            FactoryPaths(root), led, real.loop, study=True, reproduce_it=True, seeds=real.exp.seeds
        )
    # the ledger is the record: the report and the reproduction do not need the study database
    assert r.study_check is not None and r.study_check.db_exists is False and r.study_check.compared == 0
    assert r.reproduction is not None and r.reproduction.status == "match"
    assert r.counts.complete == 3


# ------------------------------------------------------------------ review round


def test_a_real_loop_is_internally_consistent_and_its_frozen_record_names_the_selected_trial(
    real: Run,
) -> None:
    r = real.report
    assert r.counts.consistent and r.counts.distinct_study_trials == r.counts.asked == 3
    assert r.frozen is not None and r.frozen.selected_trial_agrees is True
    assert (
        r.frozen.mlflow_run_id
        == "stand-in"
        == real.view.trials[r.selection.trial or 0].result["outputs"]["run"]["mlflow_run_id"]
    )  # type: ignore[index]


def test_a_truncated_real_history_is_not_reproducible(real: Run) -> None:
    """The ledger's proposals say three points were asked; a history with fewer records is not a match even
    though every point that remains was re-asked identically."""
    full = rpt.reproduce(real.view, seeds=real.exp.seeds)
    assert full.status == "match" and full.studies[0].points_asked == 3
    for keep in (2, 1):
        tuned = dict(sorted(real.view.tuned.items())[:keep])
        res = rpt.reproduce(replace(real.view, tuned=tuned), seeds=real.exp.seeds)
        (s,) = res.studies
        assert res.status == "not_reproducible" and s.replay_identical is True, keep
        assert (s.trials, s.points_asked) == (keep, 3)
        assert any(f"{keep} records for 3 points" in x for x in res.reasons)
    # an open point: the study was asked, the trial was never told, the ledger has no record of it
    last = max(real.view.tuned)
    res = rpt.reproduce(
        replace(real.view, tuned={i: e for i, e in real.view.tuned.items() if i != last}),
        seeds=real.exp.seeds,
    )
    assert res.status == "not_reproducible"
    # no record at all of a study the loop asked about
    res = rpt.reproduce(replace(real.view, tuned={}), seeds=real.exp.seeds)
    assert (
        res.status == "not_reproducible" and res.studies[0].trials == 0 and res.studies[0].points_asked == 3
    )


def test_a_ledger_whose_chain_does_not_verify_cannot_give_a_match(real: Run, tmp_path: Path) -> None:
    root = tmp_path / "tampered"
    shutil.copytree(real.root, root, symlinks=True)
    db = FactoryPaths(root).control_db
    con = sqlite3.connect(db)
    try:
        # the ledger refuses updates (append-only triggers): an attacker with file access drops them first
        for (name,) in con.execute(
            "SELECT name FROM sqlite_master WHERE type='trigger' AND tbl_name='events'"
        ).fetchall():
            con.execute(f'DROP TRIGGER "{name}"')
        con.execute("UPDATE events SET ts = '2000-01-01T00:00:00Z' WHERE seq = (SELECT MAX(seq) FROM events)")
        con.commit()
    finally:
        con.close()
    text, code = rpt.report_command(root, "req-n03", reproduce_it=True, seeds=real.exp.seeds)
    doc = json.loads(text)
    assert doc["ledger_chain_ok"] is False
    assert code == 2 and doc["reproduction"]["status"] == "not_reproducible"
    assert any("hash chain does not verify" in x for x in doc["reproduction"]["reasons"])
    # the replay itself agreed: it is the trust in the recorded history that is gone
    assert doc["reproduction"]["studies"][0]["replay_identical"] is True
    assert "ledger hash chain intact: False" in rpt.report_command(root, "req-n03", fmt="text")[0]


def test_a_corrupt_study_database_is_reported_as_refused_and_not_as_missing(
    real: Run, tmp_path: Path
) -> None:
    root = tmp_path / "corrupt-study"
    shutil.copytree(real.root, root, symlinks=True)
    db = FactoryPaths(root).factory / "tuning" / "anomaly_demo.db"
    db.write_bytes(b"not a database at all" * 50)
    with Ledger(FactoryPaths(root).control_db) as led:
        r = rpt.report_for_loop(FactoryPaths(root), led, real.loop, study=True)
    k = r.study_check
    assert k is not None and k.db_exists is True and k.pickle_free is False
    assert (k.agree, k.disagree, k.missing) == (0, [], [])
    assert sorted(k.refused) == sorted(real.view.tuned) and k.refusal_codes == ["corrupt_db"]
    assert "refused" in rpt.render_text(r) and "corrupt_db" in rpt.render_text(r)
    # a trial the (sound) study does not hold stays `missing`
    study_rows = real.report.study_check
    assert study_rows is not None and study_rows.refused == [] and study_rows.refusal_codes == []


def test_the_text_and_json_put_the_caveat_the_digest_check_and_the_version_next_to_the_result(
    real: Run,
) -> None:
    from importlib import metadata

    text, _ = rpt.report_command(real.root, "req-n03", fmt="text", reproduce_it=True, seeds=real.exp.seeds)
    line = next(x for x in text.splitlines() if "reproduction: MATCH" in x)
    nxt = text.splitlines()[text.splitlines().index(line) + 1]
    assert "RECORDED dev values" in nxt and "does not retrain or re-score" in nxt
    assert f"Optuna {metadata.version('optuna')}" in nxt
    assert "space digest verified True" in text and "replay identical True" in text
    assert "trials consumed by this request, ALL its loops" in text and "compound the selection bias" in text
    doc = json.loads(rpt.report_command(real.root, "req-n03", reproduce_it=True, seeds=real.exp.seeds)[0])
    assert doc["reproduction"]["optuna_version"] == metadata.version("optuna")
    assert doc["acceptance"]["loops_on_this_dev_split"] == 1
