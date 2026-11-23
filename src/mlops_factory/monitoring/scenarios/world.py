"""Shared pieces of the case scenario builders (O03): the scorer, replay times and step helpers.

A case module (`anomaly.py` ... `nlp.py`) returns a `CaseWorld`: the train reference frame, the dev
frame (both with split row ids, read from the D02 split files of the project; the acceptance holdout
under `.factory/operator/` is never opened) and the case's scenarios. Model outputs come from the
frozen candidate loaded through the serving loader (S01), in batches of its `max_batch`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np

from mlops_factory.feedback.rules import LabelRule, rule_for
from mlops_factory.paths import FactoryPaths

from .frames import Frame, subsample
from .replay import Monitor, Scenario, ScenarioKind, Step, rule_maturity

REPLAY_START = datetime(2026, 12, 1, tzinfo=UTC)
"""Origin of the replay times of cases without a time axis (anomaly, vision, nlp)."""
SCENARIO_GAP = timedelta(days=60)
"""Distance between the timelines of two scenarios of a case (beyond any cooldown)."""


class Scorer:
    """The frozen candidate's outputs on request records (serving loader, batches of `max_batch`)."""

    def __init__(self, paths: FactoryPaths, candidate: str) -> None:
        from mlops_factory.serving.loader import load_predictor

        self.candidate = candidate
        self.predictor = load_predictor(paths, candidate).predictor
        self.batch = int(self.predictor.info.max_batch)

    def __call__(self, records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for start in range(0, len(records), self.batch):
            out.extend(self.predictor.predict([dict(r) for r in records[start : start + self.batch]]))
        if len(out) != len(records):
            raise RuntimeError("the predictor did not answer one output per record")
        return out


@dataclass(frozen=True)
class CaseWorld:
    case: str
    candidate: str
    reference: Frame
    dev: Frame
    scenarios: tuple[Scenario, ...]
    rule: LabelRule
    concept: Frame | None = None
    """Out-of-sample rows for the concept reference (never the rows the model was trained on, never
    acceptance); None when the case has no concept reference (recommendation: ranking metric)."""
    concept_source: str = "none"
    """Where `concept` comes from, e.g. `dev rows held out from calibration (40%)`."""

    def prepare(self, paths: FactoryPaths, *, seed: int = 20261116) -> Monitor:
        return Monitor.prepare(
            paths,
            self.case,
            self.reference,
            self.dev,
            concept=self.concept,
            concept_source=self.concept_source,
            candidate=self.candidate,
            seed=seed,
        )


def split_dev(frame: Frame, share: float, seed: int) -> tuple[Frame, Frame]:
    """(concept part, calibration part): a fixed random `share` of the dev rows for the concept
    reference, the rest for calibration windows and the scenario windows (disjoint rows)."""
    n = len(frame)
    k = max(1, round(share * n))
    pick = np.random.default_rng(seed).permutation(n)
    return frame.take(np.sort(pick[:k])), frame.take(np.sort(pick[k:]))


def label_rule(paths: FactoryPaths, case: str) -> LabelRule:
    """F01's label rule of the case (delay from the data contract or F01's replay assumption)."""
    return rule_for(paths.root, case)


Transform = Callable[[np.ndarray, int], "Frame | tuple[Frame, Mapping[str, float]]"]
"""(row positions of the dev frame, step number) -> the frame of one window, optionally with the
window aggregates the scenario reports beside the DriftReport."""


def timeless_scenario(
    *,
    scenario_id: str,
    case: str,
    kind: ScenarioKind,
    summary: str,
    index: int,
    windows: int,
    rows: int,
    n_source: int,
    make: Transform,
    rule: LabelRule,
    spacing: timedelta,
    seed: int,
    audit: float | None = None,
    labels_due: bool = False,
) -> Scenario:
    """Consecutive windows of `rows` predictions (one per `spacing`) of a case without a time axis.

    Each window is checked when it closes. With `audit` (a share of the window's rows that get a label
    from people: the labelled audit sample) a last step `audit-sample` re-checks the last window once
    the audit labels are due under F01's rule (`end + delay`; covered when at least half the planned
    sample is labelled). With `labels_due` a last step `labels-mature` re-checks it once all its labels
    are due (every label observed)."""
    origin = REPLAY_START + index * SCENARIO_GAP
    steps: list[Step] = []
    last: tuple[Frame, list[datetime], datetime, datetime, np.ndarray] | None = None
    for k in range(windows):
        pos = subsample(n_source, rows, seed + 7919 * k)
        made = make(pos, k)
        frame, extras = made if isinstance(made, tuple) else (made, {})
        start = origin + k * rows * spacing
        times = [start + i * spacing for i in range(rows)]
        end = start + rows * spacing
        rng = np.random.default_rng(seed + 104729 * k)
        observed = np.ones(rows, dtype=bool) if audit is None else rng.random(rows) < audit
        mature, state = rule_maturity(times, rule, end, observed=observed)
        steps.append(
            Step(
                f"window-{k + 1}",
                frame,
                start,
                end,
                end,
                mature,
                state,
                extras=dict(extras),
            )
        )
        last = (frame, times, start, end, observed)
    if audit is not None and last is not None:
        frame, times, start, end, observed = last
        as_of = end + rule.delay
        mature, state = rule_maturity(times, rule, as_of, observed=observed, min_coverage=audit / 2)
        steps.append(Step("audit-sample", frame, start, end, as_of, mature, state))
    elif labels_due and last is not None:
        frame, times, start, end, _ = last
        as_of = end + rule.delay
        mature, state = rule_maturity(times, rule, as_of)
        steps.append(Step("labels-mature", frame, start, end, as_of, mature, state))
    return Scenario(scenario_id, case, kind, summary, tuple(steps))
