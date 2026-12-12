"""fraud scenarios (O03): transaction volume growth, a new fraud pattern (`fraud-gen/1.1.0`) under label
delay (X22).

Requests are built by the case's own builder (`cases/fraud_demo/requests.Builder`, rules H1-H3) from a
history of transactions and label events: the project's staged train/dev history for the reference
and the dev windows, a generated world for the scenarios. A window holds the amount and the history
counts of each request (`summaries.fraud_frame`), never a history entry or an identifier.

Labels are disclosed 7 days after the transaction (F01's rule, from the data contract). The case
confirms drift with mature labels (`on_drift = confirm_with_labels`): while the window's cohorts are
immature the diagnosis is `wait`; a combined window over the replayed days is checked again once
their cohorts are mature and the generator's corrections (14 days) are due, and the concept reference
uses labels in the same state (`CORRECTIONS_DUE`, `LABEL_STATE`): comparing first-disclosed window labels
with final reference labels would show a degradation that is only label noise.

- `fraud-no-drift`: kind: control; change (simulated): dev transactions; expected: keep monitoring
- `fraud-volume-growth`: kind: synthesized; change (simulated): fraud-gen/1.0.0 world with `VOLUME_FACTOR` x
  the customers (same terminals); expected: wait, then review (no degradation)
- `fraud-new-pattern`: kind: injected; change (simulated): fraud-gen/1.1.0 (terminal compromise and
  skimming) through the serving app and F01's ledger; expected: wait (X22), then improvement case on
  mature cohorts

`fraud-new-pattern` runs the frozen candidate in the real serving app with prediction records on a
virtual clock (F01 `serve_candidate`) and discloses the generated labels through F01's
`FeedbackLedger` at their times; maturity comes from F01's `cohorts` with the replay coverage policy
`COVERAGE` (a synthetic value, not a user's decision). The generated rows are not train/dev rows, so
they are never bound to a split row (F01 snapshots cannot use them for training).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from mlops_factory.data import fraud_generator as fg
from mlops_factory.feedback.rules import LabelRule
from mlops_factory.paths import FactoryPaths

from . import fraud_gen
from .diagnosis import LabelState
from .frames import ROW_ID, Frame, concat, subsample
from .replay import Scenario, Step, require_replay_project, window_state
from .summaries import fraud_frame
from .world import CaseWorld, Scorer, label_rule

CASE = "fraud_demo"
VOLUME_FACTOR = 3
WORLD = replace(
    fg.PROFILES["lite"],
    n_customers=40,
    n_days=45,
    tx_per_day_high=5.0,
    terminal_compromises_per_day=0.2,
    takeovers_per_day=0.5,
    card_tests_per_day=0.4,
    seed=20261116,
)
"""The scenario world: the fixture parameters of the fraud test projects (U02), its own seed and 45 days."""
REPLAY_DAYS = (37, 38)
PATTERN = fraud_gen.PatternParams(pattern_start_day=30)
REFERENCE_ROWS = 2000
CONCEPT_SHARE = 0.4
"""Share of the dev transactions (the earliest) kept for the concept reference."""
COVERAGE_MIN = 0.9
COVERAGE_LABELS = 40
SETTLE = timedelta(hours=1)
CORRECTIONS_DUE = timedelta(days=14)
"""fraud-gen (1.0.0 and 1.1.0) discloses a label 7 days after the transaction and corrects a wrong first
label 14 days after it. Performance is judged on labels observed after the corrections are due, for the
reference rows and the judged windows alike (a replay assumption taken from the generator; F01's cohorts
are already mature at 7 days)."""
LABEL_STATE = (
    "labels as observed 14 days + 1 hour after each transaction (corrections due), for the reference"
    " rows and the judged windows alike"
)


@dataclass(frozen=True)
class Generated:
    """Requests, summaries and labels of a generated world's replayed transactions."""

    records: list[dict[str, Any]]
    times: list[datetime]
    truth: np.ndarray
    events: pd.DataFrame  # label events of the replayed transactions (transaction_id = request key)
    keys: list[str]


def _world_start(world: fg.FraudParams) -> datetime:
    return datetime.fromisoformat(world.start.replace("Z", "+00:00")).astimezone(UTC)


def generated(
    tx: pd.DataFrame, events: pd.DataFrame, world: fg.FraudParams, days: Sequence[int]
) -> Generated:
    """Requests of the transactions of `days` with the whole generated history (rules H1-H3)."""
    from mlops_factory.cases.fraud_demo import features as ft
    from mlops_factory.cases.fraud_demo.requests import Builder

    frame = tx.rename(columns={"transaction_id": ROW_ID}).assign(transaction_id=tx["transaction_id"])
    history = ft.prepare(frame, events)
    start = _world_start(world)
    lo, hi = start + timedelta(days=min(days)), start + timedelta(days=max(days) + 1)
    times = pd.to_datetime(tx["tx_time"], utc=True)
    idx = np.flatnonzero(((times >= lo) & (times < hi)).to_numpy())
    records = Builder(history).requests(idx)
    keys = [str(tx["transaction_id"].iloc[i]) for i in idx]
    picked = events[events["transaction_id"].astype(str).isin(set(keys))].reset_index(drop=True)
    return Generated(
        records,
        [times.iloc[i].to_pydatetime() for i in idx],
        tx["is_fraud"].to_numpy(dtype=np.int64)[idx],
        picked,
        keys,
    )


def _usable(due: np.ndarray, observed: np.ndarray) -> tuple[np.ndarray, LabelState]:
    """The labels that may feed the concept check (only of a mature or partial, covered window)."""
    state = window_state(due, observed, COVERAGE_MIN)
    if state.status not in ("mature", "partial"):
        return np.zeros(len(due), dtype=bool), state
    return due & observed, state


def _labels_at(gen: Generated, as_of: datetime) -> tuple[np.ndarray, np.ndarray]:
    """(mature mask, latest label observed by `as_of`) per replayed transaction (F01's 7-day rule as
    generated: a label exists once its first version is observed; never-arriving labels stay absent)."""
    ev = gen.events.copy()
    ev["observed_at"] = pd.to_datetime(ev["observed_at"], utc=True)
    seen = ev[ev["observed_at"] <= pd.Timestamp(as_of)].sort_values(["transaction_id", "version"])
    latest = seen.groupby("transaction_id")["label"].last()
    mask = np.array([k in latest.index for k in gen.keys], dtype=bool)
    labels = np.array([int(latest.get(k, -1)) for k in gen.keys], dtype=np.int64)
    return mask, labels


class _Rows:
    def __init__(self, paths: FactoryPaths, scorer: Scorer, rule: LabelRule) -> None:
        from mlops_factory.cases.fraud_demo import pipeline as fp

        self.inputs = fp.load_inputs(paths.work / CASE)
        self.scorer = scorer
        self.maturity = max(rule.delay, CORRECTIONS_DUE) + SETTLE

    def labels_at_maturity(self, idx: np.ndarray) -> np.ndarray:
        """Each transaction's label as observed `CORRECTIONS_DUE + SETTLE` after it (`LABEL_STATE`), -1
        when none was observed by then (never arrives). The judged windows are checked when their
        corrections are due too, so both sides carry labels in the same state."""
        from mlops_factory.cases.fraud_demo import features as ft

        h = self.inputs.history
        at = h.t_us + int(self.maturity / timedelta(microseconds=1))
        label, _ = ft.labels_at(h, at)
        return label[np.asarray(idx, dtype=np.int64)]

    def frame(self, records: Sequence[dict[str, Any]], labels: np.ndarray, ids: list[str] | None) -> Frame:
        outputs = self.scorer(records)
        inputs = fraud_frame(records)
        if ids is not None:
            inputs.insert(0, ROW_ID, ids)
        out = pd.DataFrame(
            {
                "fraud_score": [float(o["fraud_score"]) for o in outputs],
                "review_recommended": [bool(o["review_recommended"]) for o in outputs],
            }
        )
        return Frame(inputs, out, labels, out["fraud_score"].to_numpy(dtype=float))

    def split_frame(self, idx: np.ndarray) -> Frame:
        """Train/dev transactions with a label at maturity (`labels_at_maturity`); the few whose label
        never arrives have no mature label and are left out, as in the windows."""
        from mlops_factory.cases.fraud_demo.requests import Builder

        idx = np.asarray(idx, dtype=np.int64)
        labels = self.labels_at_maturity(idx)
        keep = labels >= 0
        idx, labels = idx[keep], labels[keep]
        ids = [str(self.inputs.history.row_id[i]) for i in idx]
        return self.frame(Builder(self.inputs.history).requests(idx), labels, ids)


def _daily_steps(rows: _Rows, gen: Generated, world: fg.FraudParams, rule: Any) -> list[Step]:
    """One window per replayed day, checked when the day closes, and the combined window of the days
    checked once its labels are due (end + delay)."""
    frame = rows.frame(gen.records, gen.truth, None)
    times = np.array(gen.times, dtype=object)
    start = _world_start(world)
    steps: list[Step] = []
    for d in REPLAY_DAYS:
        lo, hi = start + timedelta(days=d), start + timedelta(days=d + 1)
        pos = np.flatnonzero([lo <= t < hi for t in times])
        mask, labels = _labels_at(gen, hi)
        part = frame.take(pos)
        part = Frame(part.inputs, part.outputs, labels[pos], part.scores)
        due = np.array([t + rule.delay <= hi for t in times[pos]], dtype=bool)
        steps.append(Step(f"day-{d}", part, lo, hi, hi, *_usable(due, mask[pos])))
    lo, hi = start + timedelta(days=min(REPLAY_DAYS)), start + timedelta(days=max(REPLAY_DAYS) + 1)
    as_of = hi + max(rule.delay, CORRECTIONS_DUE) + SETTLE
    mask, labels = _labels_at(gen, as_of)
    whole = Frame(frame.inputs, frame.outputs, labels, frame.scores)
    due = np.array([t + rule.delay <= as_of for t in times], dtype=bool)
    steps.append(Step("mature-cohorts", whole, lo, hi, as_of, *_usable(due, mask)))
    return steps


def build(paths: FactoryPaths, candidate: str, *, seed: int = 41) -> CaseWorld:
    scorer = Scorer(paths, candidate)
    rule = label_rule(paths, CASE)
    rows = _Rows(paths, scorer, rule)
    train_idx = rows.inputs.train_idx
    pick = np.sort(
        np.random.default_rng(seed).choice(train_idx, size=min(REFERENCE_ROWS, len(train_idx)), replace=False)
    )
    reference = rows.split_frame(pick)
    dev_idx = rows.inputs.dev_idx  # time-ordered (the D02 split keeps the transaction order)
    order = np.argsort(rows.inputs.history.t_us[dev_idx], kind="stable")
    k = round(CONCEPT_SHARE * len(dev_idx))
    concept = rows.split_frame(np.sort(dev_idx[order[:k]]))
    late = np.sort(dev_idx[order[k:]])
    dev = rows.split_frame(late)
    scenarios: list[Scenario] = []

    # control: dev transactions in two windows of the dev period (labels not yet due at the checks)
    dev_times = [datetime.fromtimestamp(int(rows.inputs.history.t_us[i]) / 1e6, UTC) for i in late]
    steps = []
    origin = min(dev_times)
    for k in range(2):
        pos = subsample(len(dev), 60, seed + 11 * k)
        start = origin + timedelta(days=k)
        end = start + timedelta(days=1)
        steps.append(
            Step(
                f"day-{k + 1}",
                dev.take(pos),
                start,
                end,
                end,
                np.zeros(60, dtype=bool),
                LabelState("immature", 0, 60),
            )
        )
    scenarios.append(
        Scenario("fraud-no-drift", CASE, "control", "dev transactions replayed unchanged", tuple(steps))
    )

    # natural: the same generator (1.0.0) with more customers on the same terminals
    grown = replace(WORLD, n_customers=WORLD.n_customers * VOLUME_FACTOR)
    tx, events = fg.generate(grown)
    gen = generated(tx, events, grown, REPLAY_DAYS)
    scenarios.append(
        Scenario(
            "fraud-volume-growth",
            CASE,
            "synthesized",
            "more customers on the same terminals: transaction volume grows",
            tuple(_daily_steps(rows, gen, grown, rule)),
            generator=fg.GENERATOR_VERSION,
            generator_source=fraud_gen.base_source_digest(),
        )
    )
    return CaseWorld(
        CASE,
        candidate,
        reference,
        dev,
        tuple(scenarios),
        rule,
        concept,
        f"the earliest {CONCEPT_SHARE:.0%} of the dev transactions (a held-out period; calibration and the"
        f" control use the later dev transactions); {LABEL_STATE}",
    )


# ----------------------------------------------------------------------------- X22 through F01


def new_pattern(paths: FactoryPaths, candidate: str) -> Scenario:
    """`fraud-new-pattern`: fraud-gen/1.1.0 transactions of `REPLAY_DAYS` predicted by the frozen
    candidate in the serving app (prediction records on a virtual clock) and their generated labels
    disclosed through F01's ledger at their times. Each day is checked when it closes (F01 cohorts:
    immature), the combined window once its cohorts are mature.

    It writes synthetic prediction records and labels into the project's control database, so it runs
    only in a project marked as a disposable replay copy (`replay.mark_replay_project`); any other
    project is refused before anything is written (`ReplayRefused`)."""
    from mlops_factory.feedback.cohorts import cohorts
    from mlops_factory.feedback.ledger import FeedbackLedger
    from mlops_factory.feedback.models import REPLAY_ACTOR, FeedbackSubmission
    from mlops_factory.feedback.replay import VirtualClock, serve_candidate
    from mlops_factory.feedback.rules import CoveragePolicy

    require_replay_project(paths)
    tag = candidate.removeprefix("sha256:")[:12]  # keys per model: each candidate's own records
    tx, events = fraud_gen.generate(WORLD, PATTERN)
    gen = generated(tx, events, WORLD, REPLAY_DAYS)
    rule = label_rule(paths, CASE)
    policy = CoveragePolicy(min_coverage=COVERAGE_MIN, min_labels=COVERAGE_LABELS)
    start = _world_start(WORLD)
    order = np.argsort(np.array([t.timestamp() for t in gen.times]), kind="stable")
    clock = VirtualClock(gen.times[int(order[0])])
    summaries = fraud_frame(gen.records)
    pid_of: dict[int, str] = {}
    ev = gen.events.copy()
    ev["observed_at"] = pd.to_datetime(ev["observed_at"], utc=True)
    key_pos = {k: i for i, k in enumerate(gen.keys)}
    disclosures = sorted(
        (o.to_pydatetime(), int(v), key_pos[str(t)], int(lab))
        for t, lab, o, v in zip(
            ev["transaction_id"], ev["label"], ev["observed_at"], ev["version"], strict=True
        )
    )
    days = [(start + timedelta(days=d), start + timedelta(days=d + 1)) for d in REPLAY_DAYS]
    whole = (days[0][0], days[-1][1])
    checks = [(f"day-{d}", lo, hi, hi) for d, (lo, hi) in zip(REPLAY_DAYS, days, strict=True)]
    judged = whole[1] + max(rule.delay, CORRECTIONS_DUE) + SETTLE
    checks.append(("mature-cohorts", whole[0], whole[1], judged))
    steps: list[Step] = []
    with (
        FeedbackLedger.open(paths, clock=clock.now) as ledger,
        serve_candidate(paths, candidate, clock) as predict,
    ):
        queue: list[tuple[datetime, int, int, int | None, int | None]] = [
            (gen.times[int(i)], 0, int(i), None, None) for i in order
        ]
        queue += [(at, 1, pos, v, lab) for at, v, pos, lab in disclosures]
        queue.sort(key=lambda e: (e[0], e[1], e[2], e[3] or 0))
        q = 0
        for name, lo, hi, as_of in checks:
            while q < len(queue) and queue[q][0] <= as_of:
                at, kind, pos, version, label = queue[q]
                clock.set(at)
                if kind == 0:
                    pid_of[pos] = predict(gen.records[pos], f"o03-fraud-{tag}-{gen.keys[pos]}")
                elif pos in pid_of and version is not None:
                    fid = f"o03-{tag}-{gen.keys[pos]}-v{version}"
                    ledger.append(
                        FeedbackSubmission(
                            feedback_id=fid,
                            prediction_id=pid_of[pos],
                            label=label,
                            source=rule.source,  # ty: ignore[invalid-argument-type]
                            observed_at=at,
                            version=version,
                            corrects=None if version == 1 else f"o03-{tag}-{gen.keys[pos]}-v{version - 1}",
                        ),
                        REPLAY_ACTOR,
                        channel="replay",
                        now=at,
                    )
                q += 1
            clock.set(as_of)
            view = cohorts(ledger, CASE, as_of, policy)
            members = {m.prediction.prediction_id: (c.status, m) for c in view.cohorts for m in c.members}
            pos_in = [p for p in sorted(pid_of, key=lambda p: gen.times[p]) if lo <= gen.times[p] < hi]
            mature = np.zeros(len(pos_in), dtype=bool)
            labels = np.full(len(pos_in), -1, dtype=np.int64)
            outputs = []
            statuses = []
            for j, p in enumerate(pos_in):
                status, member = members[pid_of[p]]
                statuses.append(status)
                assert member.prediction.output is not None
                outputs.append(member.prediction.output)
                if status == "mature" and member.status == "labelled" and member.head is not None:
                    mature[j] = True
                    labels[j] = int(rule.numeric(member.head.label))
            out = pd.DataFrame(
                {
                    "fraud_score": [float(o["fraud_score"]) for o in outputs],
                    "review_recommended": [bool(o["review_recommended"]) for o in outputs],
                }
            )
            frame = Frame(
                summaries.iloc[pos_in].reset_index(drop=True),
                out,
                labels,
                out["fraud_score"].to_numpy(dtype=float),
            )
            steps.append(Step(name, frame, lo, hi, as_of, mature, _cohort_state(statuses, mature)))
    return Scenario(
        "fraud-new-pattern",
        CASE,
        "injected",
        "a new fraud pattern (fraud-gen/1.1.0: terminal compromise and skimming) under label delay",
        tuple(steps),
        generator=fraud_gen.GENERATOR_VERSION,
        generator_source=fraud_gen.base_source_digest(),
    )


def _cohort_state(statuses: Sequence[str], mature: np.ndarray) -> LabelState:
    """The window's label state from its predictions' F01 cohort statuses."""
    k, n = int(mature.sum()), len(statuses)
    kinds = set(statuses)
    if kinds == {"mature"}:
        status = "mature"
    elif "mature" in kinds:
        status = "partial"
    elif kinds == {"insufficient_coverage"}:
        status = "insufficient_coverage"
    elif kinds <= {"unknown"}:
        status = "unknown"
    else:
        status = "immature"
    return LabelState(status, mature=k, pending=n - k)  # type: ignore[arg-type]


__all__ = ["build", "concat", "new_pattern"]
