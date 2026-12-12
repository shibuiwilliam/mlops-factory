"""X14 (selected review bias), F02's part: the accuracy of a selected review sample is never reported
as the population's; the population estimate comes from the random-audit sample only, weighted by
its inclusion probabilities (F02-S5).

The anomaly fixture project's 480 train and dev rows are predicted by its frozen candidate and bound
to their rows. The queue gets a `high_risk` request (the flagged predictions), an `uncertainty`
request, and two `random_audit` requests with very different inclusion probabilities (a small frame
of flagged predictions, a large frame of the rest), requested *after* the selected items were
reviewed: the frames still hold the reviewed predictions (the audit never depends on review
outcomes), and a sampled prediction that was already reviewed reuses its label. Simulated reviewers
(library calls with real reviewer tokens; no human) label with the rows' truth. The population's
decision accuracy is known to the test from the split's labels. The audit nonce is fixed here so the
run is reproducible; the queue draws a secret one per request otherwise.

The data are synthetic fixtures (a structure check, not performance evidence). Labels are never
printed: assertions compare aggregate values, counts and booleans.
"""

from __future__ import annotations

import math
import sqlite3
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from mlops_factory.contracts.manifests import PredictionEvent
from mlops_factory.interfaces.labeling import ReviewRequest
from mlops_factory.labeling.models import DecisionRequest, QueueDesign
from mlops_factory.testing.kits import labeling as kit

# a smaller uncertainty sample keeps the test short; 40 audit items per request (recorded design)
DESIGN = QueueDesign(uncertainty_fraction=0.05, audit_target=40)


def outputs(w: kit.ReviewWorld) -> dict[str, dict[str, Any]]:
    conn = sqlite3.connect(w.paths.control_db)
    try:
        rows = conn.execute("SELECT prediction_id, event_json FROM prediction_events").fetchall()
    finally:
        conn.close()
    return {p: dict(PredictionEvent.model_validate_json(e).output) for p, e in rows}


def label_items(desk: Any, w: kit.ReviewWorld, actor: str, item_ids: list[str], truth: dict[str, int]) -> int:
    done = 0
    for iid in item_ids:
        item = desk.store.item(iid)
        if item.state != "open":
            continue
        desk.present(w.tokens[actor], iid, channel="library")
        req = DecisionRequest(
            decision_key=f"dk-x14-{iid[3:]}",
            expected_revision=item.revision,
            action="label",
            label=truth[item.prediction_id],
        )
        desk.decide(w.tokens[actor], iid, req, channel="library")
        done += 1
    return done


def truth_of_selected(desk: Any, item_ids: list[str]) -> list[str]:
    """The prediction ids of the given items."""
    return [desk.store.item(i).prediction_id for i in item_ids]


def test_audit_sample_alone_estimates_population_quality(
    tmp_path_factory: pytest.TempPathFactory, tmp_path: Path
) -> None:
    w = kit.world(tmp_path_factory, "anomaly_demo", tmp_path)
    src_train, train_rows = kit.rows(w, None, split="train")
    src_dev, dev_rows = kit.rows(w, None)
    t0 = w.clock()
    pids = kit.seed(
        w, src_train, train_rows, start=t0 - timedelta(hours=3), step=timedelta(seconds=5), tag="tr"
    )
    pids += kit.seed(w, src_dev, dev_rows, start=t0 - timedelta(hours=1), step=timedelta(seconds=5), tag="dv")
    truth = {p: int(r.disclosures[0].label) for p, r in zip(pids, [*train_rows, *dev_rows], strict=True)}
    out = outputs(w)
    correct = {p: float(int(out[p]["review_recommended"]) == truth[p]) for p in pids}
    population = sum(correct.values()) / len(pids)
    flagged = [p for p in pids if out[p]["review_recommended"]]
    rest = [p for p in pids if not out[p]["review_recommended"]]
    assert len(pids) == 480 and 5 <= len(flagged) < 200

    def request(kind: str, ids: list[str], key: str) -> Any:
        # a fixed audit nonce makes this run reproducible (production draws a secret one per request)
        with w.queue(DESIGN, nonce="x14-fixed-nonce") as q:
            return q.request(
                ReviewRequest("anomaly_demo", kind, tuple(ids), "label_shortage", "ops-loop", request_key=key)
            )  # type: ignore[arg-type]

    hr = request("high_risk", pids, "x14-hr")
    unc = request("uncertainty", pids, "x14-unc")
    assert hr.enqueued == len(flagged) and unc.enqueued == math.ceil(0.05 * len(pids))
    rev = w.tokens["rev1"]

    with w.review_desk(DESIGN) as desk:
        selected = [i.item_id for i in desk.store.items("anomaly_demo")]
        # the selected items are reviewed first (the hardest and riskiest predictions)
        label_items(desk, w, "rev1", selected, truth)
        first = desk.estimate(rev, "anomaly_demo")
        pop = first["population_estimate"]
        assert pop["status"] == "inconclusive" and pop["value"] is None and pop["ci95"] is None
        hr_desc = first["selected_samples"]["high_risk"]
        assert hr_desc["representative"] is False and hr_desc["resolved"] == len(flagged)
        selected_accuracy = sum(correct[p] for p in flagged) / len(flagged)
        assert hr_desc["unweighted_mean"] == pytest.approx(selected_accuracy)

    # the audit comes after the review: its frames still hold every prediction (the reviewed ones too)
    audit_a = request("random_audit", flagged, "x14-audit-flagged")
    audit_b = request("random_audit", rest, "x14-audit-rest")
    assert dict(audit_a.skipped).keys() <= {"not_selected"} and dict(audit_b.skipped).keys() <= {
        "not_selected"
    }
    pi_a, pi_b = min(1.0, 40 / len(flagged)), 40 / len(rest)
    # the audit is a probability sample: the number drawn from the large frame is binomial(N, pi)
    nb = audit_b.enqueued
    assert abs(nb - len(rest) * pi_b) <= 4 * math.sqrt(len(rest) * pi_b * (1 - pi_b))
    assert request("random_audit", rest, "x14-audit-rest").replayed  # the same request: the same sample

    with w.review_desk(DESIGN) as desk:
        audited = [i for i in desk.store.items("anomaly_demo") if "random_audit" in i.kinds]
        probs = sorted({round(i.selection("random_audit").probability, 12) for i in audited})  # type: ignore[union-attr]
        assert probs == pytest.approx(sorted({round(pi_a, 12), round(pi_b, 12)}))
        # sampled predictions that were already reviewed reuse their label; the rest wait
        reused = [i for i in audited if i.state == "labelled"]
        assert {i.prediction_id for i in reused} == {i.prediction_id for i in audited} & set(
            truth_of_selected(desk, selected)
        )
        label_items(desk, w, "rev2", [i.item_id for i in audited], truth)
        final = desk.estimate(rev, "anomaly_demo")
    pop = final["population_estimate"]
    assert pop["status"] == "estimated" and pop["source"].startswith("random_audit only")
    assert pop["sampled"] == pop["resolved"] == len(audited) == audit_a.enqueued + nb
    assert pop["frame_size"] == len(pids)

    # independent Hajek estimate from the audit items' probabilities and the rows' truth
    pairs = [(i.selection("random_audit").probability, correct[i.prediction_id]) for i in audited]  # type: ignore[union-attr]
    hajek = sum(y / p for p, y in pairs) / sum(1 / p for p, _ in pairs)
    unweighted = sum(y for _, y in pairs) / len(pairs)
    assert pop["value"] == pytest.approx(hajek)
    low, high = pop["ci95"]
    assert low <= population <= high
    # the weights matter here: the unweighted audit mean over-represents the flagged frame
    assert abs(hajek - population) < abs(unweighted - population)
    # and the selected (high-risk) sample is far from the population: never reported as it
    assert abs(selected_accuracy - population) > (high - low) / 2
    assert final["selected_samples"]["high_risk"]["representative"] is False
