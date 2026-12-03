"""Cooldown, confirmation and de-duplication of drift alerts (O02).

A report's flagged signals (`drift`, or a `failed` quality/operational signal) do not each become an
alert. Per incident — (case, release or candidate, signal) — the ledger decides:

| decision | when |
|---|---|
| `suppressed_duplicate` | this window was already decided for this incident (a re-check, a replay) |
| `none` | the signal is not flagged in this window |
| `pending_confirmation` | flagged, but not yet in `confirm_windows` consecutive, non-overlapping windows |
| `suppressed_cooldown` | confirmed, but the incident was raised less than `cooldown_hours` ago |
| `raise` | confirmed and outside the cooldown: open (or re-open) the incident for diagnosis |

"This window" is the decision key (`decision_key`): the window digest for the signals of the window's
records (quality, input, prediction, operational), and the window digest together with the digest of
the label cohort for the label signals (label_prior, concept). A re-check of a window once more of its
labels have matured is a new decision of the label signals, never a duplicate of the check made while
the labels were immature (L02, the O02 follow-up of ADR-0020); the same window with the same cohort
again is a duplicate.

Confirmation counts distinct, consecutive windows by their time spans, not by call order: walking back
from the window's start, an earlier flagged window that ends at or before the chain's start, at most
one window length before it, extends the streak; an unflagged window or a longer gap ends it; windows
overlapping the chain are skipped. A window decided more than once (re-checks of a label signal) counts
with its latest decision. A window without a time span cannot be confirmed by others (it stays
`pending_confirmation` when more than one window is required).

`raise` means "diagnose" (`next_step`): it never retrains, promotes or rolls back anything; those stay
decisions of later loops with human approval (docs/design/12-drift-detection.md).

The ledger (`.factory/monitoring/drift/alerts.sqlite`) is one append-only table: triggers abort every
UPDATE and DELETE, every decision is derived from earlier rows, and one IMMEDIATE transaction covers one
report. The config passed in must be the one the report was made with (its digest), so suppression
cannot be loosened by passing another config. A ledger of the earlier layout (without decision keys) is
refused, not migrated. `streak` and `decide_action` are the same rules as pure functions over earlier
decisions (the operations loop keeps its decisions as control-ledger events and uses them).
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal

from mlops_factory.canonical import digest_json, format_utc
from mlops_factory.control.db import connect, write_tx
from mlops_factory.monitoring.drift.config import MonitoringConfig, Suppression
from mlops_factory.monitoring.drift.report import HEALTH_KINDS, DriftReport
from mlops_factory.paths import FactoryPaths

Action = Literal["raise", "pending_confirmation", "suppressed_cooldown", "suppressed_duplicate", "none"]
LABEL_KINDS = ("label_prior", "concept")
"""Signals judged on the window's label cohort: their decision key includes the cohort."""

_SCHEMA = """
CREATE TABLE IF NOT EXISTS drift_decisions (
  seq INTEGER PRIMARY KEY AUTOINCREMENT,
  incident_key TEXT NOT NULL,
  signal TEXT NOT NULL,
  decision_key TEXT NOT NULL,
  window_digest TEXT NOT NULL,
  labels_digest TEXT,
  window_start TEXT,
  window_end TEXT,
  report TEXT NOT NULL,
  config TEXT NOT NULL,
  flagged INTEGER NOT NULL,
  action TEXT NOT NULL,
  decided_at TEXT NOT NULL,
  UNIQUE (incident_key, decision_key)
);
CREATE INDEX IF NOT EXISTS drift_decisions_incident ON drift_decisions(incident_key, window_end);
CREATE TRIGGER IF NOT EXISTS drift_decisions_no_update BEFORE UPDATE ON drift_decisions
BEGIN SELECT RAISE(ABORT, 'drift decisions are append-only'); END;
CREATE TRIGGER IF NOT EXISTS drift_decisions_no_delete BEFORE DELETE ON drift_decisions
BEGIN SELECT RAISE(ABORT, 'drift decisions are append-only'); END;
"""


class AlertError(ValueError):
    """The report cannot be decided (another config than the report's, a digest that is not the report's)."""


@dataclass(frozen=True)
class AlertDecision:
    signal: str
    incident_key: str
    action: Action
    flagged: bool
    next_step: Literal["diagnose"] | None
    """Only `raise` has a next step, and it is a diagnosis: never retrain, promote or roll back."""


@dataclass(frozen=True)
class PriorDecision:
    """An earlier decision of one incident (a ledger row, or an operations-loop event)."""

    window: str
    """The window digest (several decisions of one window: the latest counts)."""
    start: str | None
    end: str | None
    flagged: bool
    action: str
    decided_at: str
    seq: int


def ledger_path(paths: FactoryPaths) -> Path:
    return paths.factory / "monitoring" / "drift" / "alerts.sqlite"


def incident_key(report: DriftReport, signal: str) -> str:
    target = report.release_id or report.candidate or "unattributed"
    return digest_json({"case": report.case, "target": target, "signal": signal})


def decision_key(report: DriftReport, signal: str) -> str:
    """What makes two decisions of one incident the same: the window, plus the label cohort for the
    label signals (a re-check on matured labels is a new decision, not a duplicate)."""
    if signal not in LABEL_KINDS:
        return report.window.digest
    labels = None if report.labels is None else report.labels.digest
    return digest_json({"window": report.window.digest, "labels": labels})


def flagged(report: DriftReport, kind: str) -> bool:
    verdict = report.signal(kind).verdict  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
    return verdict == ("failed" if kind in HEALTH_KINDS else "drift")


def _parse(stamp: str) -> datetime:
    return datetime.fromisoformat(stamp.replace("Z", "+00:00"))


def streak(prior: Iterable[PriorDecision], start: str | None, end: str | None) -> int:
    """Earlier flagged windows that continue a chain back from `start`: each ends at or before the
    chain's start, at most one window length (of the current window) before it; an unflagged one or a
    longer gap ends the chain; windows overlapping the chain are skipped. A window decided more than
    once counts with its latest decision."""
    if start is None or end is None:
        return 0
    length = _parse(end) - _parse(start)
    latest: dict[str, PriorDecision] = {}
    for p in prior:
        if p.start is None or p.end is None or p.end > start:
            continue
        cur = latest.get(p.window)
        if cur is None or p.seq > cur.seq:
            latest[p.window] = p
    ordered = sorted(latest.values(), key=lambda p: (p.end or "", p.start or "", p.seq), reverse=True)
    count, boundary = 0, start
    for p in ordered:
        assert p.start is not None and p.end is not None
        if p.end > boundary:
            continue  # overlaps a window already in the chain
        if _parse(boundary) - _parse(p.end) > length or not p.flagged:
            break
        count += 1
        boundary = p.start
    return count


def decide_action(
    prior: Iterable[PriorDecision],
    is_flagged: bool,
    start: str | None,
    end: str | None,
    now: datetime,
    sup: Suppression,
) -> Action:
    """`none`, `pending_confirmation`, `suppressed_cooldown` or `raise` for a new decision (the caller
    has already ruled out a duplicate of the same decision key)."""
    rows = list(prior)
    if not is_flagged:
        return "none"
    if 1 + streak(rows, start, end) < sup.confirm_windows:
        return "pending_confirmation"
    raised = [p.decided_at for p in rows if p.action == "raise"]
    if raised and now - _parse(max(raised)) < timedelta(hours=sup.cooldown_hours):
        return "suppressed_cooldown"
    return "raise"


class AlertLedger:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._conn = connect(path)
        columns = {r["name"] for r in self._conn.execute("PRAGMA table_info(drift_decisions)")}
        if columns and "decision_key" not in columns:  # checked before the schema touches the table
            self._conn.close()
            raise AlertError(
                f"{path.name} has the earlier layout without decision keys; it is not migrated (start a"
                " new alert ledger)"
            )
        self._conn.executescript(_SCHEMA)

    @classmethod
    def for_paths(cls, paths: FactoryPaths) -> AlertLedger:
        return cls(ledger_path(paths))

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> AlertLedger:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def record(
        self, report: DriftReport, report_digest: str, config: MonitoringConfig, *, now: datetime
    ) -> list[AlertDecision]:
        """Decide every signal of one report (see the module table); idempotent per decision key."""
        if report_digest != report.content_digest():
            raise AlertError("report_digest is not the digest of the report")
        if config.content_digest() != report.monitoring_config:
            raise AlertError("the config is not the one the report was made with (monitoring_config digest)")
        sup = config.suppression
        out: list[AlertDecision] = []
        stamp = format_utc(now)
        start = None if report.window.start is None else format_utc(report.window.start)
        end = None if report.window.end is None else format_utc(report.window.end)
        labels = None if report.labels is None else report.labels.digest
        with write_tx(self._conn) as conn:
            for sig in report.signals:
                key = incident_key(report, sig.kind)
                dkey = decision_key(report, sig.kind)
                is_flagged = flagged(report, sig.kind)
                seen = conn.execute(
                    "SELECT 1 FROM drift_decisions WHERE incident_key=? AND decision_key=?",
                    (key, dkey),
                ).fetchone()
                if seen is not None:
                    out.append(AlertDecision(sig.kind, key, "suppressed_duplicate", is_flagged, None))
                    continue
                action = decide_action(self._prior(conn, key, start), is_flagged, start, end, now, sup)
                conn.execute(
                    "INSERT INTO drift_decisions(incident_key, signal, decision_key, window_digest,"
                    " labels_digest, window_start, window_end, report, config, flagged, action, decided_at)"
                    " VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        key,
                        sig.kind,
                        dkey,
                        report.window.digest,
                        labels if sig.kind in LABEL_KINDS else None,
                        start,
                        end,
                        report_digest,
                        report.monitoring_config,
                        int(is_flagged),
                        action,
                        stamp,
                    ),
                )
                out.append(
                    AlertDecision(
                        sig.kind, key, action, is_flagged, "diagnose" if action == "raise" else None
                    )
                )
        return out

    @staticmethod
    def _prior(conn: sqlite3.Connection, key: str, start: str | None) -> list[PriorDecision]:
        """The incident's raises (for the cooldown) and the windows that end at or before `start`
        (for the confirmation streak)."""
        rows = conn.execute(
            "SELECT seq, window_digest, window_start, window_end, flagged, action, decided_at"
            " FROM drift_decisions WHERE incident_key=? AND (action='raise'"
            " OR (window_start IS NOT NULL AND window_end IS NOT NULL AND window_end <= ?))",
            (key, start or ""),
        ).fetchall()
        return [
            PriorDecision(
                window=r["window_digest"],
                start=r["window_start"],
                end=r["window_end"],
                flagged=bool(r["flagged"]),
                action=r["action"],
                decided_at=r["decided_at"],
                seq=int(r["seq"]),
            )
            for r in rows
        ]

    def decisions(self) -> list[dict[str, object]]:
        rows = self._conn.execute(
            "SELECT signal, action, flagged, window_digest, labels_digest, window_start, window_end,"
            " report, decided_at FROM drift_decisions ORDER BY seq"
        ).fetchall()
        return [dict(r) for r in rows]
