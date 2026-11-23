"""Retention periods (docs/design/10-security.md: initial values; a change is a new version of this file)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from mlops_factory.paths import FactoryPaths

PAYLOAD_SUBDIR = ("work", "payloads")


@dataclass(frozen=True)
class RetentionPolicy:
    """`event_days`: prediction events (and their idempotency records) and feedback events.
    `payload_days`: input payloads that can be regenerated from their source."""

    event_days: int = 30
    payload_days: int = 7

    def __post_init__(self) -> None:
        if self.event_days < 1 or self.payload_days < 1:
            raise ValueError("a retention period is at least one day")

    def event_cutoff(self, now: datetime) -> datetime:
        return now - timedelta(days=self.event_days)

    def payload_cutoff(self, now: datetime) -> datetime:
        return now - timedelta(days=self.payload_days)


DEFAULT_POLICY = RetentionPolicy()


def payload_dir(paths: FactoryPaths) -> Path:
    """Where regenerable input payloads are staged (`.factory/work/payloads/`)."""
    return paths.factory.joinpath(*PAYLOAD_SUBDIR)
