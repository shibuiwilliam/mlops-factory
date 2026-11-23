"""Test doubles: a virtual clock and an in-memory tracker with failure injection (H03).

The virtual clock replays label delays and Mac sleep without touching the OS
clock. The tracker double mimics the MLflow calls the Factory relies on and can
be told to be down or to lose a response after committing (X05).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any


class FakeClock:
    def __init__(self, start: datetime | None = None) -> None:
        self._now = start or datetime(2026, 11, 14, tzinfo=UTC)
        if self._now.tzinfo is None:
            raise ValueError("FakeClock needs an aware datetime")
        self.sleeps: list[float] = []

    def now(self) -> datetime:
        return self._now

    def monotonic(self) -> float:
        return self._now.timestamp()

    def advance(self, seconds: float = 0, **kw: float) -> datetime:
        self._now += timedelta(seconds=seconds, **kw)
        return self._now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.advance(seconds)

    def suspend(self, hours: float) -> datetime:
        """A Mac sleep: wall time jumps, nothing ran in between."""
        return self.advance(hours * 3600)


class TrackerDown(ConnectionError):
    pass


class ResponseLost(TimeoutError):
    """The server committed the write but the client never saw the answer."""


@dataclass
class FakeRun:
    run_id: str
    experiment: str
    tags: dict[str, str]
    params: dict[str, str] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    status: str = "RUNNING"


class FakeTracker:
    def __init__(self) -> None:
        self.runs: dict[str, FakeRun] = {}
        self.versions: dict[str, list[dict[str, Any]]] = {}
        self.down = False
        self.lose_next_response = False
        self._ids = itertools.count(1)

    def _gate(self) -> None:
        if self.down:
            raise TrackerDown("tracking server unavailable")

    def _answer(self, value: Any) -> Any:
        if self.lose_next_response:
            self.lose_next_response = False
            raise ResponseLost("response lost after commit")
        return value

    def create_run(self, experiment: str, tags: dict[str, str]) -> str:
        self._gate()
        run_id = f"run{next(self._ids):04d}"
        self.runs[run_id] = FakeRun(run_id, experiment, dict(tags))
        return str(self._answer(run_id))

    def search_runs(self, tag: str, value: str) -> list[str]:
        self._gate()
        return [r.run_id for r in self.runs.values() if r.tags.get(tag) == value]

    def log_metric(self, run_id: str, key: str, value: float) -> None:
        self._gate()
        self.runs[run_id].metrics[key] = value

    def set_terminated(self, run_id: str, status: str) -> None:
        self._gate()
        self.runs[run_id].status = status

    def create_model_version(self, name: str, run_id: str, tags: dict[str, str]) -> int:
        self._gate()
        versions = self.versions.setdefault(name, [])
        versions.append({"version": len(versions) + 1, "run_id": run_id, "tags": dict(tags)})
        return int(self._answer(len(versions)))

    def search_versions(self, name: str, tag: str, value: str) -> list[int]:
        self._gate()
        return [v["version"] for v in self.versions.get(name, []) if v["tags"].get(tag) == value]
