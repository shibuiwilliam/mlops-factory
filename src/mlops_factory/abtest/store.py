"""Plans, runs and records of A/B experiments in the control database (S06, migration 0009, ADR-0049).

Time comes from the store's clock (`clock`, injectable; default the system clock in UTC). No caller
chooses the analysis time, the read time of records, the start or the stop time, and no record may carry
a time later than now. Every write and every analysis checks the clock inside its transaction:
- it must not be ahead of the system clock by more than `MAX_CLOCK_SKEW` (a process with a clock set to
  the future cannot fix a final analysis, or write records, from partial data);
- it must not be behind the stored high-water mark (`ab_clock`, the latest time any store wrote at) by
  more than `MAX_CLOCK_SKEW`; within the skew the store's time is the high-water mark, and the mark only
  moves forward.
A test can run on a virtual clock by placing its plan in the past of the system clock.

- `register_plan`: stores the immutable plan under its digest. A second, different plan of the same
  experiment must be the next version (a new digest); the same (experiment, version) with another digest
  is a `PlanConflict`. A stored plan is re-validated and its digest re-checked when it is read.
- `start`/`stop` (now): only a registered plan without pending values, within its planned period.
  Starting a newer version of a running experiment ends the older run as `superseded`: its data stays
  under its own digest and is never analysed under the new one. A stopped run (an emergency stop) can
  only be `inconclusive` or `invalid`.
- `assign`/`assign_many`: the plan's hash arm (`assignment.assign`), recorded once per subject; later
  requests of the subject read the recorded arm. Unknown subjects follow the plan's policy and are
  counted without any id. No subject enters before the start, after a stop, at/after the fixed end or
  with a time later than now.
- `record_predictions` (generated, with the arm that served them and the fallback reason; inside the run),
  `record_exposures` (shown, or not shown with a reason; at the latest at the run's last label cut-off)
  and `record_outcomes` (subject ids normalised like assignments; a conversion outcome is 0 or 1) are
  separate records. No record is accepted after the final analysis is fixed. An identical resend of a
  prediction, exposure or outcome id is not stored twice; a different prediction or exposure under a
  stored id is refused (`RecordError`); a different outcome under a stored id is stored and reported as a
  duplicate (the analysis is then `invalid`).
- `analyse` (as of now, records read and the analysis recorded in one transaction): every look is
  recorded. A look before the end of the run is an interim look: its report is `inconclusive` without an
  estimate, and later reports count it. The first analysis after the last label cut-off is the final one
  and is fixed: later calls return the same report. A stored final that names another plan is refused as
  an integrity error (it does not silently close the plan).

Limit: these rules hold for code that goes through `ABStore` and the CLI. A process of the same user can
write the SQLite file directly or call the pure `analysis.analyse` with a `RecordSet` of its own making.

Nothing here logs or returns subject ids, outcome values or records other than to the caller that
passed them; reports hold counts and aggregates only.
"""

from __future__ import annotations

import math
import sqlite3
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import TracebackType

import numpy as np

from mlops_factory.abtest.analysis import (
    EndState,
    RecordSet,
    RunInfo,
    analyse,
    from_micros,
    micros,
    run_end,
)
from mlops_factory.abtest.assignment import (
    AssignmentDecision,
    UnknownSubject,
    arm_index,
    assign,
    buckets,
    normalize_subject,
)
from mlops_factory.abtest.plan import ABPlan
from mlops_factory.abtest.report import ABReport
from mlops_factory.canonical import canonical_bytes, digest_json, format_utc, loads_strict
from mlops_factory.control.db import connect, migrate, write_tx
from mlops_factory.paths import FactoryPaths

_CHUNK = 500
Clock = Callable[[], datetime]
MAX_CLOCK_SKEW = timedelta(seconds=5)  # tolerated difference between clocks of processes on one machine
_SKEW_US = MAX_CLOCK_SKEW // timedelta(microseconds=1)


class ABError(RuntimeError):
    pass


class PlanNotFound(ABError):
    pass


class PlanConflict(ABError):
    pass


class PlanNotReady(ABError):
    pass


class ExperimentNotRunning(ABError):
    pass


class ExperimentClosed(ABError):
    pass


class RecordError(ABError):
    pass


class ClockError(ABError):
    """A time later than now, or a clock that went back behind an earlier analysis."""


@dataclass(frozen=True)
class PredictionRow:
    prediction_id: str
    subject_id: str
    served_arm: str
    at: datetime
    fallback_reason: str | None = None


@dataclass(frozen=True)
class ExposureRow:
    exposure_id: str
    prediction_id: str
    shown: bool
    at: datetime
    reason: str | None = None  # why it was not shown (explained); None when shown


@dataclass(frozen=True)
class OutcomeRow:
    outcome_id: str
    subject_id: str
    value: float  # conversion: 1 (converted) or 0 (an observed non-conversion); mean: the unit's value
    event_at: datetime
    observed_at: datetime


def system_clock() -> datetime:
    return datetime.now(UTC)


class ABStore:
    def __init__(self, conn: sqlite3.Connection, *, clock: Clock | None = None) -> None:
        self._conn = conn
        self._clock = clock or system_clock
        self._plans: dict[str, ABPlan] = {}

    @classmethod
    def open(cls, path: Path, *, clock: Clock | None = None) -> ABStore:
        conn = connect(path)
        try:
            migrate(conn)
        except BaseException:
            conn.close()
            raise
        return cls(conn, clock=clock)

    @classmethod
    def for_paths(cls, paths: FactoryPaths, *, clock: Clock | None = None) -> ABStore:
        return cls.open(paths.control_db, clock=clock)

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> ABStore:
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        self.close()

    @property
    def connection(self) -> sqlite3.Connection:
        return self._conn

    def _clock_now(self, high_water_us: int | None) -> int:
        """The store's time (microseconds): its clock, refused if ahead of the system clock or behind the
        stored high-water mark (each beyond `MAX_CLOCK_SKEW`); never earlier than the high-water mark."""
        t = self._clock()
        if t.tzinfo is None:
            raise ClockError("the clock returned a naive datetime")
        us = micros(t)
        if us > micros(system_clock()) + _SKEW_US:
            raise ClockError("the store's clock is ahead of the system clock")
        if high_water_us is not None:
            if us < high_water_us - _SKEW_US:
                raise ClockError("the store's clock is behind times already stored")
            us = max(us, high_water_us)
        return us

    def _high_water(self, c: sqlite3.Connection) -> int | None:
        row = c.execute("SELECT high_water_us FROM ab_clock WHERE id=1").fetchone()
        return None if row is None else int(row[0])

    def _now_in(self, c: sqlite3.Connection) -> datetime:
        """The store's time inside a write transaction; it advances the stored high-water mark."""
        hw = self._high_water(c)
        us = self._clock_now(hw)
        when = from_micros(us)
        if hw is None:
            c.execute(
                "INSERT INTO ab_clock(id, high_water_us, updated_at) VALUES (1,?,?)", (us, format_utc(when))
            )
        elif us > hw:
            c.execute("UPDATE ab_clock SET high_water_us=?, updated_at=? WHERE id=1", (us, format_utc(when)))
        return when

    def now_in(self, c: sqlite3.Connection) -> datetime:
        """The store's time inside the caller's write transaction (advances the high-water mark)."""
        return self._now_in(c)

    def now(self) -> datetime:
        """The store's current time (checked like a write's, without advancing the high-water mark)."""
        return from_micros(self._clock_now(self._high_water(self._conn)))

    @staticmethod
    def _not_after(times: Iterable[int], now: datetime, what: str) -> None:
        limit = micros(now)
        if any(t > limit for t in times):
            raise ClockError(f"{what} later than now")

    # ------------------------------------------------------------------ plans and runs

    def register_plan(self, plan: ABPlan) -> str:
        digest = plan.digest()
        text = canonical_bytes(plan).decode("utf-8")
        with write_tx(self._conn) as c:
            when = self._now_in(c)
            same = c.execute("SELECT 1 FROM ab_plans WHERE plan_digest=?", (digest,)).fetchone()
            if same is not None:
                return digest
            rows = c.execute(
                "SELECT version, case_id FROM ab_plans WHERE experiment_id=? ORDER BY version",
                (plan.experiment_id,),
            ).fetchall()
            if any(r["version"] == plan.version for r in rows):
                raise PlanConflict(
                    f"{plan.experiment_id} v{plan.version} is already registered with another digest;"
                    " a changed plan is a new version"
                )
            expected = (rows[-1]["version"] + 1) if rows else 1
            if plan.version != expected:
                raise PlanConflict(f"the next version of {plan.experiment_id} is {expected}")
            if rows and rows[-1]["case_id"] != plan.case:
                raise PlanConflict("a new version cannot change the case of an experiment")
            c.execute(
                "INSERT INTO ab_plans(plan_digest, experiment_id, version, case_id, plan_json, registered_at)"
                " VALUES (?,?,?,?,?,?)",
                (digest, plan.experiment_id, plan.version, plan.case, text, format_utc(when)),
            )
        self._plans[digest] = plan
        return digest

    def plan(self, digest: str) -> ABPlan:
        cached = self._plans.get(digest)
        if cached is not None:
            return cached
        row = self._conn.execute("SELECT plan_json FROM ab_plans WHERE plan_digest=?", (digest,)).fetchone()
        if row is None:
            raise PlanNotFound(f"no plan {digest}")
        plan = ABPlan.model_validate(loads_strict(row["plan_json"]))
        if plan.digest() != digest:
            raise ABError(f"stored plan {digest} does not match its digest")
        self._plans[digest] = plan
        return plan

    def versions(self, experiment_id: str) -> list[tuple[int, str]]:
        rows = self._conn.execute(
            "SELECT version, plan_digest FROM ab_plans WHERE experiment_id=? ORDER BY version",
            (experiment_id,),
        ).fetchall()
        return [(int(r["version"]), str(r["plan_digest"])) for r in rows]

    def run_info(self, digest: str) -> RunInfo:
        rows = self._conn.execute(
            "SELECT state, at_us FROM ab_runs WHERE plan_digest=? ORDER BY seq", (digest,)
        ).fetchall()
        started = next((from_micros(r["at_us"]) for r in rows if r["state"] == "started"), None)
        end = next((r for r in rows if r["state"] != "started"), None)
        if end is None:
            return RunInfo(started, None)
        state: EndState = "stopped" if end["state"] == "stopped" else "superseded"
        return RunInfo(started, from_micros(end["at_us"]), state)

    def start(self, digest: str) -> None:
        with write_tx(self._conn) as c:
            self.start_in(c, digest)

    def start_in(self, c: sqlite3.Connection, digest: str) -> datetime:
        """`start` inside the caller's write transaction on this store's connection (S09: the online
        binding is written in the same transaction); returns the start time."""
        plan = self.plan(digest)
        pending = plan.pending()
        if pending:
            raise PlanNotReady(f"plan values still pending (a human decides them): {', '.join(pending)}")
        when = self._now_in(c)
        if when < plan.starts_at:
            raise ExperimentNotRunning("the plan's start time has not come")
        if when >= plan.ends_at:
            raise ExperimentClosed("the plan's fixed end has passed")
        us = micros(when)
        if c.execute("SELECT 1 FROM ab_runs WHERE plan_digest=?", (digest,)).fetchone() is not None:
            raise ABError("this plan was already started")
        others = c.execute(
            "SELECT r.plan_digest, p.version FROM ab_runs r JOIN ab_plans p USING (plan_digest)"
            " WHERE r.experiment_id=? AND r.state='started' AND r.plan_digest<>?"
            " AND NOT EXISTS (SELECT 1 FROM ab_runs e WHERE e.plan_digest=r.plan_digest"
            " AND e.state<>'started')",
            (plan.experiment_id, digest),
        ).fetchall()
        for o in others:
            if int(o["version"]) > plan.version:
                raise PlanConflict("a newer version of this experiment is running")
            c.execute(
                "INSERT INTO ab_runs(plan_digest, experiment_id, state, reason, at, at_us)"
                " VALUES (?,?,'superseded',?,?,?)",
                (
                    o["plan_digest"],
                    plan.experiment_id,
                    f"version {plan.version} started",
                    format_utc(when),
                    us,
                ),
            )
        c.execute(
            "INSERT INTO ab_runs(plan_digest, experiment_id, state, reason, at, at_us)"
            " VALUES (?,?,'started',NULL,?,?)",
            (digest, plan.experiment_id, format_utc(when), us),
        )
        return when

    def stop(self, digest: str, *, reason: str) -> None:
        with write_tx(self._conn) as c:
            self.stop_in(c, digest, reason=reason)

    def stop_in(self, c: sqlite3.Connection, digest: str, *, reason: str) -> datetime:
        """`stop` inside the caller's write transaction on this store's connection; returns the stop time."""
        plan = self.plan(digest)
        when = self._now_in(c)
        self._check_running(c, digest, plan, micros(when))
        c.execute(
            "INSERT INTO ab_runs(plan_digest, experiment_id, state, reason, at, at_us)"
            " VALUES (?,?,'stopped',?,?,?)",
            (digest, plan.experiment_id, reason[:200], format_utc(when), micros(when)),
        )
        return when

    def _check_period(self, c: sqlite3.Connection, digest: str, plan: ABPlan, times: Sequence[int]) -> None:
        """Every time is inside the run and not later than now (the run is one interval)."""
        if times:
            self._not_after(times, self._now_in(c), "a record time")
            self._check_running(c, digest, plan, min(times))
            self._check_running(c, digest, plan, max(times))

    def _check_running(self, c: sqlite3.Connection, digest: str, plan: ABPlan, us: int) -> None:
        rows = c.execute("SELECT state, at_us FROM ab_runs WHERE plan_digest=?", (digest,)).fetchall()
        start = next((r["at_us"] for r in rows if r["state"] == "started"), None)
        if start is None or us < start:
            raise ExperimentNotRunning("the experiment is not running at that time")
        end = next((r for r in rows if r["state"] != "started"), None)
        if end is not None and us >= end["at_us"]:
            raise ExperimentClosed(f"the experiment was {end['state']}")
        if us >= micros(plan.ends_at):
            raise ExperimentClosed("the experiment reached its fixed end")

    def _check_not_final(self, c: sqlite3.Connection, digest: str) -> None:
        if self._final(c, digest) is not None:
            raise ExperimentClosed("the final analysis of this plan is fixed; no record is accepted")

    def _final(self, c: sqlite3.Connection, digest: str) -> ABReport | None:
        """The fixed final report of the plan, validated; a stored final naming another plan is refused."""
        row = c.execute(
            "SELECT report_json FROM ab_analyses WHERE plan_digest=? AND final=1", (digest,)
        ).fetchone()
        if row is None:
            return None
        report = ABReport.model_validate(loads_strict(row["report_json"]))
        if report.plan_digest != digest:
            raise ABError("the stored final report of this plan names another plan (integrity)")
        return report

    # ------------------------------------------------------------------ assignment

    def assign(
        self, digest: str, subject_id: str | None, *, at: datetime | None = None
    ) -> AssignmentDecision:
        decision = self.assign_many(digest, [subject_id], [at or self.now()])[0]
        if decision is None:
            raise UnknownSubject("the plan refuses requests without a subject id")
        return decision

    def assign_many(
        self, digest: str, subject_ids: Sequence[str | None], ats: Sequence[datetime]
    ) -> list[AssignmentDecision | None]:
        """Decisions in input order; None for an unknown subject the plan refuses (counted)."""
        if len(subject_ids) != len(ats):
            raise ValueError("one time per subject")
        plan = self.plan(digest)
        decisions = [
            assign(plan, s, digest=digest) if normalize_subject(s) is not None else None for s in subject_ids
        ]
        out: list[AssignmentDecision | None] = []
        with write_tx(self._conn) as c:
            self._check_not_final(c, digest)
            self._check_period(c, digest, plan, [micros(t) for t in ats])
            known = [d.subject_id for d in decisions if d is not None and d.subject_id is not None]
            recorded = self._recorded_arms(c, digest, known)
            fresh: dict[str, tuple[object, ...]] = {}
            for d, t in zip(decisions, ats, strict=True):
                if d is None or d.subject_id is None or d.subject_id in recorded or d.subject_id in fresh:
                    continue
                fresh[d.subject_id] = (
                    digest,
                    d.subject_id,
                    d.arm,
                    d.bucket,
                    d.probability,
                    format_utc(t),
                    micros(t),
                )
            c.executemany(
                "INSERT INTO ab_assignments(plan_digest, subject_id, arm, bucket, probability, assigned_at,"
                " assigned_us) VALUES (?,?,?,?,?,?,?)",
                list(fresh.values()),
            )
            recorded.update({s: str(row[2]) for s, row in fresh.items()})
            for d, t in zip(decisions, ats, strict=True):
                if d is None:
                    action = "served_control" if plan.unknown_subject == "control_excluded" else "refused"
                    c.execute(
                        "INSERT INTO ab_unknown_subjects(plan_digest, action, at, at_us) VALUES (?,?,?,?)",
                        (digest, action, format_utc(t), micros(t)),
                    )
                    out.append(assign(plan, None, digest=digest) if action == "served_control" else None)
                    continue
                assert d.subject_id is not None
                arm = recorded[d.subject_id]
                if arm != d.arm:  # the subject keeps the arm it was first given; the analysis flags it
                    prob = next(a.probability for a in plan.arms if a.name == arm)
                    d = AssignmentDecision(d.experiment_id, digest, d.subject_id, arm, prob, d.bucket, True)
                out.append(d)
        return out

    def _recorded_arms(
        self, c: sqlite3.Connection, digest: str, subjects: Sequence[str | None]
    ) -> dict[str, str]:
        keys = sorted({s for s in subjects if s is not None})
        out: dict[str, str] = {}
        for i in range(0, len(keys), _CHUNK):
            part = keys[i : i + _CHUNK]
            marks = ",".join("?" * len(part))
            for r in c.execute(
                f"SELECT subject_id, arm FROM ab_assignments WHERE plan_digest=? AND subject_id IN ({marks})",  # noqa: S608
                (digest, *part),
            ):
                out[r["subject_id"]] = r["arm"]
        return out

    # ------------------------------------------------------------------ records

    def record_predictions(self, digest: str, rows: Iterable[PredictionRow]) -> int:
        """Stores generated predictions; returns how many were new."""
        with write_tx(self._conn) as c:
            return self.record_predictions_in(c, digest, rows)

    def record_predictions_in(self, c: sqlite3.Connection, digest: str, rows: Iterable[PredictionRow]) -> int:
        """`record_predictions` inside the caller's write transaction on this store's connection (S09: a
        worker records the prediction and its A/B row in one transaction)."""
        plan = self.plan(digest)
        names = {a.name for a in plan.arms}
        rows = list(rows)
        new = 0
        self._check_not_final(c, digest)
        self._check_period(c, digest, plan, [micros(r.at) for r in rows])
        arms = self._recorded_arms(c, digest, [normalize_subject(r.subject_id) for r in rows])
        for r in rows:
            subject = normalize_subject(r.subject_id)
            assigned = arms.get(subject) if subject is not None else None
            if subject is None or assigned is None:
                raise RecordError("a prediction for a subject that is not assigned under this plan")
            if r.served_arm not in names:
                raise RecordError("served arm is not an arm of the plan")
            if (r.served_arm != assigned) != (r.fallback_reason is not None):
                raise RecordError(
                    "an arm other than the assigned one serves only as a fallback with a reason"
                )
            prior = c.execute(
                "SELECT plan_digest, subject_id, served_arm, fallback_reason, at_us FROM ab_predictions"
                " WHERE prediction_id=?",
                (r.prediction_id,),
            ).fetchone()
            values = (digest, subject, r.served_arm, r.fallback_reason, micros(r.at))
            if prior is not None:
                if tuple(prior) != values:
                    raise RecordError("prediction id already recorded with another content")
                continue
            c.execute(
                "INSERT INTO ab_predictions(prediction_id, plan_digest, subject_id, assigned_arm,"
                " served_arm, fallback_reason, at, at_us) VALUES (?,?,?,?,?,?,?,?)",
                (r.prediction_id, digest, subject, assigned, r.served_arm, r.fallback_reason,
                 format_utc(r.at), micros(r.at)),
            )  # fmt: skip
            new += 1
        return new

    def record_exposures(self, digest: str, rows: Iterable[ExposureRow]) -> int:
        """Stores exposures (shown, or not shown with a reason); returns how many were new."""
        plan = self.plan(digest)
        end_at, _ = run_end(plan, self.run_info(digest))
        cutoff = micros(end_at + plan.window + plan.maturity)
        rows = list(rows)
        new = 0
        with write_tx(self._conn) as c:
            self._not_after((micros(r.at) for r in rows), self._now_in(c), "an exposure time")
            self._check_not_final(c, digest)
            for r in rows:
                if r.shown == (r.reason is not None):
                    raise RecordError(
                        "a prediction that was not shown needs a reason (and a shown one has none)"
                    )
                if micros(r.at) > cutoff:
                    raise ExperimentClosed("an exposure after the run's last label cut-off is not accepted")
                pred = c.execute(
                    "SELECT at_us FROM ab_predictions WHERE prediction_id=? AND plan_digest=?",
                    (r.prediction_id, digest),
                ).fetchone()
                if pred is None:
                    raise RecordError("an exposure of a prediction not recorded under this plan")
                if micros(r.at) < pred["at_us"]:
                    raise RecordError("an exposure cannot precede its prediction")
                prior = c.execute(
                    "SELECT exposure_id, prediction_id, shown, reason FROM ab_exposures"
                    " WHERE exposure_id=? OR prediction_id=?",
                    (r.exposure_id, r.prediction_id),
                ).fetchall()
                values = (r.exposure_id, r.prediction_id, int(r.shown), r.reason)
                if prior:
                    if len(prior) == 1 and tuple(prior[0]) == values:
                        continue
                    raise RecordError("a prediction has one exposure record; this one conflicts")
                c.execute(
                    "INSERT INTO ab_exposures(exposure_id, plan_digest, prediction_id, shown, reason, at,"
                    " at_us) VALUES (?,?,?,?,?,?,?)",
                    (r.exposure_id, digest, r.prediction_id, int(r.shown), r.reason, format_utc(r.at),
                     micros(r.at)),
                )  # fmt: skip
                new += 1
        return new

    def record_outcomes(self, digest: str, rows: Iterable[OutcomeRow]) -> list[str]:
        """Per row: `recorded`, `replayed` (identical resend, not stored again) or `conflict` (stored:
        another content under a stored outcome id; the analysis reports a duplicate outcome)."""
        plan = self.plan(digest)
        conversion = plan.primary is None or plan.primary.kind == "conversion"
        rows = list(rows)
        out: list[str] = []
        with write_tx(self._conn) as c:
            self._not_after(
                (micros(r.observed_at) for r in rows), self._now_in(c), "an outcome observation time"
            )
            self._check_not_final(c, digest)
            for r in rows:
                subject = normalize_subject(r.subject_id)
                if subject is None:
                    raise RecordError("an outcome needs a subject id")
                if r.observed_at < r.event_at:
                    raise RecordError("an outcome cannot be observed before it happened")
                value = float(r.value)
                if not math.isfinite(value) or (conversion and value not in (0.0, 1.0)):
                    raise RecordError("an outcome value is finite (conversion: 0 or 1)")
                content = digest_json(
                    {
                        "subject_id": subject,
                        "value": value,
                        "event_at": r.event_at,
                        "observed_at": r.observed_at,
                    }
                )
                prior = [
                    row["content_digest"]
                    for row in c.execute(
                        "SELECT content_digest FROM ab_outcomes WHERE plan_digest=? AND outcome_id=?",
                        (digest, r.outcome_id),
                    )
                ]
                if content in prior:
                    out.append("replayed")
                    continue
                c.execute(
                    "INSERT INTO ab_outcomes(plan_digest, outcome_id, subject_id, value, content_digest,"
                    " event_at, event_us, observed_at, observed_us) VALUES (?,?,?,?,?,?,?,?,?)",
                    (digest, r.outcome_id, subject, value, content, format_utc(r.event_at),
                     micros(r.event_at), format_utc(r.observed_at), micros(r.observed_at)),
                )  # fmt: skip
                out.append("conflict" if prior else "recorded")
        return out

    # ------------------------------------------------------------------ analysis

    def load_records(self, digest: str) -> RecordSet:
        """The plan's records as of the store's now (the read time is never chosen by the caller)."""
        return self._load(self._conn, digest, self.now())

    def _load(self, c: sqlite3.Connection, digest: str, read_at: datetime) -> RecordSet:
        plan = self.plan(digest)
        index = {a.name: i for i, a in enumerate(plan.arms)}
        rows = c.execute(
            "SELECT subject_id, arm, assigned_us FROM ab_assignments WHERE plan_digest=?"
            " ORDER BY assigned_us, subject_id",
            (digest,),
        ).fetchall()
        subjects = [r["subject_id"] for r in rows]
        position = {s: i for i, s in enumerate(subjects)}
        expected = arm_index(plan.probabilities, buckets(plan.experiment_id, plan.salt, subjects))
        preds = c.execute(
            "SELECT p.subject_id, p.served_arm, p.fallback_reason IS NOT NULL AS fb, p.at_us, e.shown"
            " FROM ab_predictions p LEFT JOIN ab_exposures e ON e.prediction_id = p.prediction_id"
            " WHERE p.plan_digest=? ORDER BY p.at_us, p.prediction_id",
            (digest,),
        ).fetchall()
        outs = c.execute(
            "SELECT outcome_id, subject_id, value, event_us, observed_us FROM ab_outcomes WHERE plan_digest=?"
            " ORDER BY seq",
            (digest,),
        ).fetchall()
        first: dict[str, sqlite3.Row] = {}
        repeated: set[str] = set()
        for o in outs:
            if o["outcome_id"] in first:
                repeated.add(o["outcome_id"])
            else:
                first[o["outcome_id"]] = o
        kept = list(first.values())
        unknown = dict(
            c.execute(
                "SELECT action, COUNT(*) FROM ab_unknown_subjects WHERE plan_digest=? GROUP BY action",
                (digest,),
            ).fetchall()
        )
        return RecordSet(
            arm=np.asarray([index[r["arm"]] for r in rows], dtype=np.intp),
            expected_arm=np.asarray(expected, dtype=np.intp),
            assigned_us=np.asarray([r["assigned_us"] for r in rows], dtype=np.int64),
            pred_subject=np.asarray([position[p["subject_id"]] for p in preds], dtype=np.intp),
            pred_served=np.asarray([index[p["served_arm"]] for p in preds], dtype=np.intp),
            pred_fallback=np.asarray([bool(p["fb"]) for p in preds], dtype=bool),
            pred_us=np.asarray([p["at_us"] for p in preds], dtype=np.int64),
            pred_exposure=np.asarray(
                [-1 if p["shown"] is None else int(p["shown"]) for p in preds], dtype=np.int8
            ),
            out_subject=np.asarray([position.get(o["subject_id"], -1) for o in kept], dtype=np.intp),
            out_value=np.asarray([o["value"] for o in kept], dtype=np.float64),
            out_event_us=np.asarray([o["event_us"] for o in kept], dtype=np.int64),
            out_observed_us=np.asarray([o["observed_us"] for o in kept], dtype=np.int64),
            out_rows=len(outs),
            out_duplicate_ids=len(repeated),
            read_at_us=micros(read_at),
            unknown_subject_requests=int(unknown.get("served_control", 0)) + int(unknown.get("refused", 0)),
            refused_unknown_subjects=int(unknown.get("refused", 0)),
        )

    def final_report(self, digest: str) -> ABReport | None:
        return self._final(self._conn, digest)

    def analyse(self, digest: str) -> ABReport:
        """The report as of now, read and recorded in one transaction. The first report after the last
        label cut-off is final and fixed: later calls return it."""
        plan = self.plan(digest)
        with write_tx(self._conn) as c:
            fixed = self._final(c, digest)
            if fixed is not None:
                return fixed
            when = self._now_in(c)
            us = micros(when)
            run = self.run_info(digest)
            end_at, _ = run_end(plan, run)
            interim = c.execute(
                "SELECT COUNT(*) FROM ab_analyses WHERE plan_digest=? AND as_of_us<?",
                (digest, micros(end_at)),
            ).fetchone()[0]
            try:
                records = self._load(c, digest, when)
                report = analyse(plan, digest, run, records, when, interim_analyses=int(interim))
            except ValueError as exc:  # e.g. a record (written past the API) later than now
                raise ABError(f"analysis refused: {exc}") from exc
            c.execute(
                "INSERT INTO ab_analyses(plan_digest, as_of, as_of_us, final, verdict, report_digest,"
                " report_json, at) VALUES (?,?,?,?,?,?,?,?)",
                (digest, format_utc(when), us, int(report.phase == "complete"), report.verdict,
                 report.content_digest(), canonical_bytes(report).decode("utf-8"), format_utc(when)),
            )  # fmt: skip
        return report
