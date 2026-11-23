"""Deterministic crash injection for recovery tests (W04: X01–X03, X05, X17)."""

from __future__ import annotations

import os

CRASH_ENV = "FACTORY_CRASH_AT"


def crash_point(name: str) -> None:
    """Terminate the process abruptly (no cleanup, like a power loss) at a named point."""
    if os.environ.get(CRASH_ENV) == name:
        os._exit(137)
