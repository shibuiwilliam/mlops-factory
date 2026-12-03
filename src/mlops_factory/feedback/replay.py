"""Replay of label disclosure on a virtual clock (F01). Results are simulated, not real feedback.

A `ReplaySource` (`feedback.sources.replay_source`) lists train/dev rows of one case with the time
the prediction is made (`at`), the request record and the label disclosures the case's rule implies:

- fraud: the generator's label events (version 1 seven days after the transaction, injected wrong
  first labels corrected seven days later as version 2; labels that never arrive are not disclosed);
- forecast: the demand of `[t, t+1h)` at `t + 1h`;
- recommendation: the basket at its purchase time;
- anomaly / vision / nlp: the label after the rule's replay delay (1 day / 2 hours / 6 hours).

`ReplayDriver` runs the timeline in time order on a `VirtualClock`: at a row's `at` it predicts
through the real serving app with prediction records (`serve_candidate`: `PredictionStore` on the
virtual clock, so the event's `event_at` is the replay time) and binds the row to the prediction
(`FeedbackLedger.bind_input`, checked against the keyed input digest); at a disclosure's time (plus
an optional arrival lag, to inject late or out-of-order arrival) it appends the label through the
ledger as `replay-driver` (role service, channel `replay`). `advance(until)` stops at a virtual time,
so a test can look at the ledger between steps; nothing is disclosed before its time.

The acceptance holdout (`.factory/operator/`) is never read: sources read only the train/dev split
files and the staged work directory.
"""

from __future__ import annotations

import hashlib
import threading
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

from mlops_factory.paths import FactoryPaths

from .ledger import FeedbackLedger
from .models import REPLAY_ACTOR, AppendResult, FeedbackRefused, FeedbackSubmission

Predict = Callable[[dict[str, Any], str], str]
"""(request record, idempotency key) -> prediction id of the record."""


class ReplayError(RuntimeError):
    pass


class VirtualClock:
    """A settable UTC clock that only moves forward (the replay's time)."""

    def __init__(self, start: datetime) -> None:
        self._t = start.astimezone(UTC)
        self._lock = threading.Lock()

    def now(self) -> datetime:
        with self._lock:
            return self._t

    def epoch(self) -> float:
        return self.now().timestamp()

    def set(self, t: datetime) -> None:
        t = t.astimezone(UTC)
        with self._lock:
            if t < self._t:
                raise ReplayError("the virtual clock does not move backwards")
            self._t = t


@dataclass(frozen=True)
class Disclosure:
    at: datetime  # when the label is observed (its event time)
    label: Any  # wire form; None with an unobserved reason
    version: int = 1
    unobserved_reason: str | None = None


@dataclass(frozen=True)
class ReplayRow:
    row_id: str
    split: Literal["train", "dev"]
    at: datetime
    record: dict[str, Any] = field(repr=False)
    disclosures: tuple[Disclosure, ...] = field(repr=False)

    @property
    def tag(self) -> str:
        return hashlib.sha256(f"{self.split}\0{self.row_id}".encode()).hexdigest()[:20]


@dataclass(frozen=True)
class ReplaySource:
    case: str
    split_manifest: str
    source: str  # the contract's label source (`original` / `synthetic_truth`)
    rows: tuple[ReplayRow, ...]


def feedback_id(case: str, row: ReplayRow, version: int) -> str:
    return f"rp-{case}-{row.tag}-v{version}"


@dataclass(frozen=True)
class _Step:
    at: datetime
    order: int  # 0 predict, 1 disclose (a prediction comes before its own label at the same time)
    seq: int
    row: ReplayRow
    disclosure: Disclosure | None = None


@dataclass
class ReplayLog:
    predictions: dict[str, str] = field(default_factory=dict)  # row tag -> prediction id
    appended: list[tuple[str, AppendResult]] = field(default_factory=list)  # (row tag, result)
    refused: list[tuple[str, str]] = field(default_factory=list)  # (row tag, code)


class ReplayDriver:
    """Runs one source's predictions and disclosures in virtual time order."""

    def __init__(
        self,
        ledger: FeedbackLedger,
        source: ReplaySource,
        clock: VirtualClock,
        predict: Predict,
        *,
        arrival_lag: Callable[[ReplayRow, Disclosure], timedelta] | None = None,
    ) -> None:
        self.ledger, self.source, self.clock, self.predict = ledger, source, clock, predict
        self.log = ReplayLog()
        steps: list[_Step] = []
        seq = 0
        for row in source.rows:
            if row.split not in ("train", "dev"):
                raise ReplayError("a replay uses train and dev rows only")
            steps.append(_Step(row.at, 0, seq, row))
            seq += 1
            for d in row.disclosures:
                if d.at < row.at:
                    raise ReplayError("a label cannot be observed before its prediction")
                lag = arrival_lag(row, d) if arrival_lag is not None else timedelta(0)
                if lag < timedelta(0):
                    raise ReplayError("an arrival lag cannot be negative")
                steps.append(_Step(d.at + lag, 1, seq, row, d))
                seq += 1
        self._steps = sorted(steps, key=lambda s: (s.at, s.order, s.seq))
        self._next = 0

    @property
    def done(self) -> bool:
        return self._next >= len(self._steps)

    def times(self) -> list[datetime]:
        return [s.at for s in self._steps]

    def advance(self, until: datetime | None = None) -> ReplayLog:
        """Run every step at or before `until` (all when None); the clock ends at `until`."""
        while self._next < len(self._steps):
            step = self._steps[self._next]
            if until is not None and step.at > until:
                break
            self.clock.set(step.at)
            if step.disclosure is None:
                self._predict(step.row)
            else:
                self._disclose(step.row, step.disclosure)
            self._next += 1
        if until is not None and until > self.clock.now():
            self.clock.set(until)
        return self.log

    def _predict(self, row: ReplayRow) -> None:
        key = f"rp-{self.source.case}-{row.tag}"
        pid = self.predict(row.record, key)
        self.log.predictions[row.tag] = pid
        self.ledger.bind_input(
            pid,
            split=row.split,
            row_id=row.row_id,
            split_manifest=self.source.split_manifest,
            record=row.record,
            bound_by=REPLAY_ACTOR.actor_id,
            now=self.clock.now(),
        )

    def _disclose(self, row: ReplayRow, d: Disclosure) -> None:
        pid = self.log.predictions.get(row.tag)
        if pid is None:
            raise ReplayError("a disclosure for a row that was not predicted")
        case = self.source.case
        sub = FeedbackSubmission(
            feedback_id=feedback_id(case, row, d.version),
            prediction_id=pid,
            label=d.label,
            unobserved_reason=d.unobserved_reason,  # ty: ignore[invalid-argument-type]  # validated
            source=self.source.source,  # ty: ignore[invalid-argument-type]  # the contract's label source
            observed_at=d.at,
            version=d.version,
            corrects=None if d.version == 1 else feedback_id(case, row, d.version - 1),
        )
        try:
            result = self.ledger.append(sub, REPLAY_ACTOR, channel="replay", now=self.clock.now())
        except FeedbackRefused as exc:
            self.log.refused.append((row.tag, exc.code))
            return
        self.log.appended.append((row.tag, result))


@contextmanager
def serve_candidate(paths: FactoryPaths, candidate: str, clock: VirtualClock) -> Generator[Predict]:
    """Predictions of a frozen candidate through the real serving app (S01) with durable prediction
    records (S02) whose clock is the virtual clock, in process (an ASGI client, no socket)."""
    from starlette.testclient import TestClient

    from mlops_factory.serving.app import create_app
    from mlops_factory.serving.loader import load_predictor
    from mlops_factory.serving.records import PredictionStore, ReleaseRef, bundle_summary_fields

    loaded = load_predictor(paths, candidate)
    release = ReleaseRef.single(
        loaded.predictor.info,
        artifact_digest=loaded.object_digest,
        bundle=loaded.object_digest,
        summary_fields=bundle_summary_fields(loaded.bundle_dir),
    )
    store = PredictionStore.open(paths.control_db, release, clock=clock.epoch)
    try:
        app = create_app(loaded.predictor, recorder=store, warm_up=False)
        with TestClient(app, base_url="http://127.0.0.1") as client:

            def predict(record: dict[str, Any], key: str) -> str:
                r = client.post("/v1/predict", json={"records": [record]}, headers={"Idempotency-Key": key})
                if r.status_code != 200:
                    code = (
                        r.json().get("error")
                        if r.headers.get("content-type", "").startswith("application/json")
                        else None
                    )
                    raise ReplayError(f"the serving app answered {r.status_code} ({code})")
                return f"{r.headers['x-prediction-id']}.0"

            yield predict
    finally:
        store.close()
