"""Replay of drift scenarios on a virtual clock: DriftReports, alert decisions and diagnoses (O03).

A replay never writes where live monitoring reads. `ReplayWorkspace` is a directory
`.factory/replays/drift/<replay id>/` of the project with a structured marker (`replay.json`:
`simulated: true`, the case, the candidate, the synthetic replay values, where the concept reference
came from, the calibration windows); O02's storage functions are pointed at it (it is used as the
root of a `FactoryPaths`), so the config versions, the baseline, the reports and the alert ledgers of
a replay live there and never under `.factory/monitoring/drift/<case>/` or `.factory/reports/drift/`.
Steps that write synthetic predictions or labels into the project's own stores (the F01 fraud replay)
also require the project to be marked as a disposable replay copy (`mark_replay_project`).

`Monitor.prepare` sets a case up with the O02 library only:

- the input/output/label profiles are built from the case's **train** rows (`build_baseline`, rows
  checked against the split assignment);
- the concept reference (the primary metric and its bootstrap replicates) is computed with O02's
  `concept_reference` on **out-of-sample** rows the caller passes (dev rows kept out of calibration,
  or a held-out replay period; never acceptance): a model scored on its own training rows would make
  every later window look degraded;
- the config versions v1..v3 (`settings.py`) are stored, then O02's `calibrate` derives v4 from
  no-drift **dev** windows (subsamples of the dev rows, rows verified; `CAP` false alarms per signal
  and window, measured on held-out windows). The calibrated thresholds are used as they are.

`Monitor.run(scenario)` walks the scenario's steps on a `VirtualClock` (F01; it only moves forward).
Each step is one window `[start, end)` of serving rows (`simulated`) checked at `as_of`:

1. `window_from_frame(split="serving")` and the label cohort of the rows whose label is mature at
   `as_of` and whose window (cohort) is sufficiently covered (`cohort_from_arrays`; other labels are
   not even passed in);
2. `check` -> `DriftReport`, stored content-addressed in the workspace; a step with `compare_global`
   also stores the same window checked without the seasonal baseline (X21: both are recorded, only
   the configured, seasonal one is diagnosed and alerted);
3. the O02 alert ledger of the scenario decides each signal's incident (confirmation, cooldown,
   duplicates);
4. `diagnosis.diagnose` gives the closed-set diagnosis from the report and the label state.

Nothing here trains, freezes, promotes or rolls back (`factory_state` lets a test check that).
Results (`ScenarioRun.as_dict`) hold verdicts, field keys, counts and digests only.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
import sqlite3
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import numpy as np

from mlops_factory.canonical import canonical_bytes, digest_json
from mlops_factory.feedback.replay import VirtualClock
from mlops_factory.feedback.rules import LabelRule
from mlops_factory.lineage.docs import write_once
from mlops_factory.monitoring.drift.alerts import AlertLedger
from mlops_factory.monitoring.drift.baseline import (
    Baseline,
    build_baseline,
    concept_reference,
    frame_digest,
    store_baseline,
)
from mlops_factory.monitoring.drift.calibrate import calibrate
from mlops_factory.monitoring.drift.config import MonitoringConfig, default_config, store_config
from mlops_factory.monitoring.drift.report import DriftReport, store_report
from mlops_factory.monitoring.drift.signals import check
from mlops_factory.monitoring.drift.windows import LabelCohort, Window, cohort_from_arrays, window_from_frame
from mlops_factory.paths import FactoryPaths

from .diagnosis import Decision, Evidence, LabelState, OnDrift, diagnose
from .frames import Frame, subsample
from .settings import (
    CALIBRATION_WINDOWS,
    CAP,
    SETTINGS_AT,
    is_replay_config,
    o03_config,
    replay_limits_config,
    settings,
)

ScenarioKind = Literal["control", "synthesized", "injected"]
"""`control`: dev rows replayed unchanged; `synthesized`: a change that also occurs without anyone
injecting it (season, mix, volume, catalog), synthesized from dev rows or a generator for the replay;
`injected`: a fault or shift injected on purpose. All are simulated."""
CALIBRATED_BY = "o03-scenarios"
REPLAY_SCHEMA = "factory.drift_replay/v1"
REPLAY_PROJECT_FILE = "replay-project.json"
CONCEPT_FILE = "concept_reference.json"


class ReplayRefused(RuntimeError):
    """A replay step would write synthetic records into a project that is not a replay copy."""


# ----------------------------------------------------------------------------- label maturity (F01)


def rule_maturity(
    times: Sequence[datetime],
    rule: LabelRule,
    as_of: datetime,
    *,
    observed: np.ndarray | None = None,
    min_coverage: float = 1.0,
) -> tuple[np.ndarray, LabelState]:
    """Rows whose label may feed the concept check at `as_of` under F01's label watermark
    (`as_of - rule.delay`): the prediction time is at or before the watermark and a label was observed
    (`observed`: e.g. the rows of a labelled audit sample, the labels that arrived; all by default).

    The state follows F01's cohort statuses (`window_state`). Only `mature` and `partial` windows pass
    labels on; an `insufficient_coverage` window passes none (its arrived labels are counted, never
    used), so a concept verdict always rests on sufficiently covered, mature labels."""
    watermark = as_of - rule.delay
    due = np.array([t <= watermark for t in times], dtype=bool)
    seen = np.ones(len(due), dtype=bool) if observed is None else np.asarray(observed, dtype=bool)
    state = window_state(due, seen, min_coverage)
    if state.status not in ("mature", "partial"):
        return np.zeros(len(due), dtype=bool), state
    return due & seen, state


def window_state(due: np.ndarray, observed: np.ndarray, min_coverage: float) -> LabelState:
    """`immature` (nothing due), `insufficient_coverage` (the due rows' observed share is below
    `min_coverage`, or none observed), `mature` (all due and covered), `partial` (some due, covered).
    `mature` counts the labels that may be used (0 unless covered); `pending` the others."""
    n = len(due)
    n_due = int(due.sum())
    k = int((due & observed).sum())
    if n_due == 0:
        return LabelState("immature", mature=0, pending=n)
    if k == 0 or k / n_due < min_coverage:
        return LabelState("insufficient_coverage", mature=0, pending=n)
    status = "mature" if n_due == n else "partial"
    return LabelState(status, mature=k, pending=n - k)  # type: ignore[arg-type]


# ----------------------------------------------------------------------------- scenarios


@dataclass(frozen=True)
class Step:
    name: str
    frame: Frame
    start: datetime
    end: datetime
    as_of: datetime
    mature: np.ndarray | None
    """Rows whose label is mature at `as_of` (None: labels are not followed in this step)."""
    labels: LabelState
    compare_global: bool = False
    extras: Mapping[str, float] = field(default_factory=dict)
    """Window aggregates the scenario reports beside the DriftReport (rates, shares; no values)."""

    def __post_init__(self) -> None:
        if not self.start < self.end <= self.as_of:
            raise ValueError("a step checks a closed window: start < end <= as_of")
        if self.mature is not None and len(self.mature) != len(self.frame):
            raise ValueError("the maturity mask must be aligned with the rows")


@dataclass(frozen=True)
class Scenario:
    id: str
    case: str
    kind: ScenarioKind
    summary: str
    steps: tuple[Step, ...]
    generator: str | None = None
    generator_source: str | None = None
    """Digest of the generator code the scenario's data come from (e.g. fraud-gen/1.1.0's base)."""
    simulated: bool = True
    """Always True here: fixture data replays and injected transforms are synthetic."""


@dataclass(frozen=True)
class StepResult:
    step: str
    as_of: datetime
    report: str
    verdict: str
    signals: Mapping[str, str]
    drift_fields: Mapping[str, tuple[str, ...]]
    quality_failed: tuple[str, ...]
    alerts: Mapping[str, str]
    decision: Decision
    rows: int
    global_report: str | None = None
    global_signals: Mapping[str, str] | None = None
    global_drift_fields: Mapping[str, tuple[str, ...]] | None = None
    extras: Mapping[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "step": self.step,
            "as_of": self.as_of.isoformat(),
            "rows": self.rows,
            "report": self.report,
            "verdict": self.verdict,
            "signals": dict(self.signals),
            "drift_fields": {k: list(v) for k, v in self.drift_fields.items()},
            "quality_failed": list(self.quality_failed),
            "alerts": dict(self.alerts),
            "decision": self.decision.as_dict(),
            "extras": {k: (None if not math.isfinite(v) else round(v, 6)) for k, v in self.extras.items()},
        }
        if self.global_report is not None:
            out["global"] = {
                "report": self.global_report,
                "signals": dict(self.global_signals or {}),
                "drift_fields": {k: list(v) for k, v in (self.global_drift_fields or {}).items()},
            }
        return out


@dataclass(frozen=True)
class ScenarioRun:
    scenario: str
    case: str
    kind: ScenarioKind
    generator: str | None
    simulated: bool
    steps: tuple[StepResult, ...]
    generator_source: str | None = None
    replay: str | None = None
    """Project-relative path of the replay workspace the reports and alerts are stored in."""
    concept_reference: Mapping[str, Any] = field(default_factory=dict)
    """Where the concept reference the steps were judged against comes from (rows, label state)."""

    @property
    def diagnoses(self) -> tuple[str, ...]:
        return tuple(s.decision.diagnosis for s in self.steps)

    @property
    def final(self) -> str:
        return self.steps[-1].decision.diagnosis

    def as_dict(self) -> dict[str, Any]:
        return {
            "scenario": self.scenario,
            "case": self.case,
            "kind": self.kind,
            "generator": self.generator,
            "generator_source": self.generator_source,
            "simulated": self.simulated,
            "replay": self.replay,
            "concept_reference": dict(self.concept_reference),
            "diagnoses": list(self.diagnoses),
            "final": self.final,
            "steps": [s.as_dict() for s in self.steps],
        }


# ----------------------------------------------------------------------------- monitor


def mark_replay_project(paths: FactoryPaths, *, reason: str) -> Path:
    """Mark a project as a disposable replay copy: steps that write synthetic predictions and labels
    into the project's own stores (the F01 fraud replay) refuse any other project."""
    body = {"schema_version": REPLAY_SCHEMA, "kind": "replay_project", "simulated": True, "reason": reason}
    target = paths.factory / "replays" / REPLAY_PROJECT_FILE
    write_once(target, canonical_bytes(body))
    return target


def require_replay_project(paths: FactoryPaths) -> None:
    marker = paths.factory / "replays" / REPLAY_PROJECT_FILE
    if not marker.is_file():
        raise ReplayRefused(
            "this project is not marked as a replay copy (mark_replay_project): synthetic predictions"
            " and labels are never written into a live project"
        )


@dataclass(frozen=True)
class ReplayWorkspace:
    """Where one replay keeps its configs, baseline, reports and alert ledgers (never live paths)."""

    project: FactoryPaths
    replay_id: str

    @classmethod
    def new(cls, project: FactoryPaths, prefix: str) -> ReplayWorkspace:
        """A fresh workspace `<prefix>-r<NNNN>` (the next free run number, claimed with an exclusive
        mkdir): every `Monitor.prepare` starts with its own configs, reports and alert ledgers, so a
        rerun is never suppressed as a duplicate of an earlier run's windows."""
        base = project.factory / "replays" / "drift"
        base.mkdir(parents=True, exist_ok=True)
        for n in range(1, 10_000):
            ws = cls(project, f"{prefix}-r{n:04d}")
            try:
                ws.root.mkdir()
            except FileExistsError:
                continue
            return ws
        raise ReplayRefused("no free replay workspace number left")

    @property
    def root(self) -> Path:
        return self.project.factory / "replays" / "drift" / self.replay_id

    @property
    def store(self) -> FactoryPaths:
        """O02's storage functions write below `<root>/.factory/` (configs, baselines, reports)."""
        return FactoryPaths(self.root)

    @property
    def marker(self) -> Path:
        return self.root / "replay.json"

    def alerts(self, scenario_id: str) -> Path:
        return self.root / "alerts" / f"{scenario_id}.sqlite"

    def relative(self) -> str:
        return self.root.relative_to(self.project.root).as_posix()

    def write_marker(self, body: Mapping[str, Any]) -> None:
        write_once(self.marker, canonical_bytes({"schema_version": REPLAY_SCHEMA, "simulated": True, **body}))


def _fields(report: DriftReport, verdict: str) -> dict[str, tuple[str, ...]]:
    return {
        s.kind: tuple(f.field for f in s.fields if f.verdict == verdict)
        for s in report.signals
        if any(f.verdict == verdict for f in s.fields)
    }


@dataclass(frozen=True)
class Prepared:
    configs: tuple[str, ...]
    """Digests of the stored config versions v1..v4."""
    baseline: str
    fit_windows: int
    held_out_windows: int
    concept_rows: int
    concept: Mapping[str, Any] = field(default_factory=dict)
    """Where the concept reference comes from (also `concept_reference.json` in the workspace)."""


class Monitor:
    """One case's calibrated monitoring (O02) and its replays, kept in a `ReplayWorkspace`."""

    def __init__(
        self,
        workspace: ReplayWorkspace,
        config: MonitoringConfig,
        baseline: Baseline,
        prepared: Prepared,
        candidate: str | None = None,
    ) -> None:
        if not is_replay_config(config):
            raise ReplayRefused("a replay monitors only configs marked as simulated replay values")
        self.workspace, self.config, self.baseline, self.prepared = workspace, config, baseline, prepared
        self.paths = workspace.store
        self.candidate = candidate
        self.case = config.case
        self.on_drift: OnDrift = settings(config.case).on_drift

    @classmethod
    def prepare(
        cls,
        paths: FactoryPaths,
        case: str,
        reference: Frame,
        dev: Frame,
        *,
        concept: Frame | None = None,
        concept_source: str = "none",
        candidate: str | None = None,
        seed: int = 20261116,
        windows: int | None = None,
    ) -> Monitor:
        """Profiles from `reference` (train rows), the concept reference from `concept` (out-of-sample
        rows described by `concept_source`; None: no concept reference) and calibration on subsamples
        of `dev` (dev rows). Everything is stored in a new replay workspace of `paths`."""
        s = settings(case)
        v1 = default_config(case)
        v2 = o03_config(case)
        v3 = replay_limits_config(v2)
        baseline = build_baseline(
            v3,
            reference.inputs,
            split="train",
            created_at=SETTINGS_AT,
            paths=paths,
            outputs=reference.outputs,
            labels=reference.labels,
        )
        concept_rows = 0
        if concept is not None and concept.labels is not None and concept.scores is not None:
            ref = concept_reference(v3, np.asarray(concept.labels), np.asarray(concept.scores, dtype=float))
            baseline = Baseline.model_validate(
                {**baseline.model_dump(mode="python"), "concept": ref.model_dump(mode="python")}
            )
            concept_rows = len(concept)
        need = max(windows or CALIBRATION_WINDOWS, math.ceil(2.0 / CAP))
        size = min(s.window_rows, len(dev))
        fit: list[Window] = []
        held: list[Window] = []
        fit_c: list[LabelCohort] = []
        held_c: list[LabelCohort] = []
        for k in range(2 * need):
            part = dev.take(subsample(len(dev), size, seed + k))
            w = window_from_frame(v3, part.inputs, split="dev", paths=paths, outputs=part.outputs)
            (fit if k < need else held).append(w)
            if part.labels is not None:
                c = cohort_from_arrays(w, part.labels, part.scores)
                (fit_c if k < need else held_c).append(c)
        v4 = calibrate(
            v3,
            baseline,
            fit,
            held,
            false_alarm_cap=CAP,
            calibrated_at=SETTINGS_AT,
            calibrated_by=CALIBRATED_BY,
            fit_cohorts=fit_c,
            held_out_cohorts=held_c,
        )
        setup = digest_json(
            {"case": case, "candidate": candidate, "seed": seed, "config": v4.content_digest()}
        ).removeprefix("sha256:")[:16]
        ws = ReplayWorkspace.new(paths, f"{case}-{setup}")
        store = ws.store
        base_digest, _ = store_baseline(store, baseline)
        digests = tuple(store_config(store, c)[0] for c in (v1, v2, v3, v4))
        concept_digest = None
        if concept is not None and concept_rows:
            concept_digest = digest_json(
                {"inputs": frame_digest(concept.inputs, list(concept.inputs.columns)), "rows": concept_rows}
            )
        concept_info: dict[str, Any] = {
            "baseline": base_digest,
            "profiles_split": baseline.split,
            "source": concept_source if concept_rows else "none",
            "rows": concept_rows,
            "rows_digest": concept_digest,
            "metric": None if baseline.concept is None else baseline.concept.metric,
            "note": "the stored baseline's split names its input, output and label profiles; its concept"
            " reference comes from the rows named here, not from that split",
        }
        write_once(ws.root / CONCEPT_FILE, canonical_bytes(concept_info))
        ws.write_marker(
            {
                "kind": "drift_replay",
                "case": case,
                "candidate": candidate,
                "configs": list(digests),
                "baseline": base_digest,
                "synthetic_values": settings(case).limits(),
                "concept_reference": concept_info,
                "calibration": {
                    "cap": CAP,
                    "fit_windows": len(fit),
                    "held_out_windows": len(held),
                    "seed": seed,
                },
            }
        )
        prepared = Prepared(digests, base_digest, len(fit), len(held), concept_rows, concept_info)
        return cls(ws, v4, baseline, prepared, candidate)

    def _cohort(self, window: Window, step: Step) -> LabelCohort | None:
        frame = step.frame
        if step.mature is None or frame.labels is None:
            return None
        mask = np.asarray(step.mature, dtype=bool)
        known = [v if m else None for v, m in zip(frame.labels.tolist(), mask, strict=True)]
        return cohort_from_arrays(window, known, frame.scores, mature=mask, as_of=step.as_of)

    def run(self, scenario: Scenario, *, clock: VirtualClock | None = None) -> ScenarioRun:
        if scenario.case != self.case:
            raise ValueError("the scenario is for another case")
        clock = clock or VirtualClock(scenario.steps[0].as_of)
        results: list[StepResult] = []
        with AlertLedger(self.workspace.alerts(scenario.id)) as alerts:
            for step in scenario.steps:
                clock.set(step.as_of)
                frame = step.frame.without_ids()
                window = window_from_frame(
                    self.config,
                    frame.inputs,
                    split="serving",
                    outputs=frame.outputs,
                    start=step.start,
                    end=step.end,
                    simulated=scenario.simulated,
                )
                window = dataclasses.replace(window, candidate=self.candidate)
                cohort = self._cohort(window, step)
                report = check(window, self.baseline, self.config, labels=cohort, created_at=clock.now())
                digest, _ = store_report(self.paths, report)
                actions = alerts.record(report, digest, self.config, now=clock.now())
                decision = diagnose(Evidence.of(report, step.labels, self.on_drift))
                g_digest = g_signals = g_fields = None
                if step.compare_global:
                    g = check(
                        window,
                        self.baseline,
                        self.config,
                        labels=cohort,
                        seasonal=False,
                        created_at=clock.now(),
                    )
                    g_digest, _ = store_report(self.paths, g)
                    g_signals = {str(s.kind): str(s.verdict) for s in g.signals}
                    g_fields = _fields(g, "drift")
                results.append(
                    StepResult(
                        step=step.name,
                        as_of=clock.now(),
                        report=digest,
                        verdict=report.verdict,
                        signals={s.kind: s.verdict for s in report.signals},
                        drift_fields=_fields(report, "drift"),
                        quality_failed=tuple(_fields(report, "failed").get("quality", ())),
                        alerts={a.signal: a.action for a in actions},
                        decision=decision,
                        rows=window.rows,
                        global_report=g_digest,
                        global_signals=g_signals,
                        global_drift_fields=g_fields,
                        extras=dict(step.extras),
                    )
                )
        return ScenarioRun(
            scenario.id,
            scenario.case,
            scenario.kind,
            scenario.generator,
            scenario.simulated,
            tuple(results),
            scenario.generator_source,
            self.workspace.relative(),
            dict(self.prepared.concept),
        )


# ----------------------------------------------------------------------------- state outside monitoring

MONITORING_OUTPUTS = ("replays",)
"""What a replay may write under `.factory/`: its workspaces and the replay-project marker. The live
drift paths (`monitoring/drift`, `reports/drift`) are compared like every other file."""
TRAINING_TABLES = (
    "trials",
    "jobs",
    "reservations",
    "reservation_scopes",
    "requests",
    "budgets",
    "charges",
    "evaluation_intake",
    "evaluator_registrations",
    "release_operations",
    "release_op_events",
    "release_permits",
    "permit_uses",
    "permit_revocations",
    "route_requests",
    "ab_plans",
    "ab_runs",
    "feedback_snapshots",
)
"""Control tables of training, evaluation, release, routing and snapshots: a replay never adds rows."""


def _tree(root: Path, skip: Iterable[str]) -> dict[str, str]:
    skipped = tuple(root / s for s in skip)
    out: dict[str, str] = {}
    if not root.is_dir():
        return out
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.is_symlink() or any(p.is_relative_to(s) for s in skipped):
            continue
        if p.suffix in (".sqlite-wal", ".sqlite-shm", ".lock") or p.name.endswith(("-wal", "-shm")):
            continue
        out[p.relative_to(root).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def factory_state(paths: FactoryPaths) -> dict[str, Any]:
    """Digests of every file under `.factory/` except the drift outputs, the control database and the
    live serving/feedback logs, plus the row counts of the training/release control tables. Comparing
    two states shows whether anything but drift monitoring was written (no training, freezing,
    promotion or rollback)."""
    skip = (*MONITORING_OUTPUTS, "control.sqlite", "events", "logs", "locks", "operator")
    files = _tree(paths.factory, skip)  # the acceptance holdout under operator/ is never opened
    files.pop("control.sqlite", None)
    tables: dict[str, int] = {}
    if paths.control_db.is_file():
        conn = sqlite3.connect(f"file:{paths.control_db}?mode=ro", uri=True)
        try:
            names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            for t in TRAINING_TABLES:
                if t in names:
                    # t is one of the fixed names of TRAINING_TABLES, never input
                    tables[t] = int(conn.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0])  # noqa: S608
        finally:
            conn.close()
    return {"files": files, "tables": tables}


def changes(before: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, list[str]]:
    """Names (never contents) of the files and tables that differ between two `factory_state`s."""
    fb, fa = before["files"], after["files"]
    tb, ta = before["tables"], after["tables"]
    return {
        "files": sorted(k for k in set(fb) | set(fa) if fb.get(k) != fa.get(k)),
        "tables": sorted(k for k in set(tb) | set(ta) if tb.get(k, 0) != ta.get(k, 0)),
    }


def times_between(start: datetime, n: int, step: timedelta) -> list[datetime]:
    return [start + i * step for i in range(n)]
