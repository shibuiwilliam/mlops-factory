"""Structured JSON-lines logging with size caps and secret redaction (H01)."""

from __future__ import annotations

import json
import os
import re
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SECRET_KEY = re.compile(r"(token|secret|password|passwd|api[_-]?key|authorization|cookie|credential)", re.I)
SECRET_VALUE = re.compile(
    r"(sk-[A-Za-z0-9_\-]{8,}|ghp_[A-Za-z0-9]{8,}|AKIA[0-9A-Z]{12,}|fct_[A-Za-z0-9_\-]{20,}"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY)"
)
MAX_VALUE_CHARS = 2000
_lock = threading.Lock()


def redact(value: Any, key: str = "") -> Any:
    if key and SECRET_KEY.search(key):
        return "[REDACTED]"
    if isinstance(value, str):
        value = SECRET_VALUE.sub("[REDACTED]", value)
        return value if len(value) <= MAX_VALUE_CHARS else value[:MAX_VALUE_CHARS] + "…[truncated]"
    if isinstance(value, dict):
        return {k: redact(v, str(k)) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [redact(v) for v in value[:200]]
    if isinstance(value, int | float | bool) or value is None:
        return value
    return redact(str(value))


class JsonlLogger:
    """Append-only JSON lines. When the file passes `max_bytes` it is rotated once
    (`.1`), so logs can never grow without bound."""

    def __init__(self, path: Path, max_bytes: int = 5 * 1024 * 1024) -> None:
        self.path = path
        self.max_bytes = max_bytes
        path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, event: str, **fields: Any) -> None:
        record = {
            "ts": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "event": event,
            "pid": os.getpid(),
            **redact(fields),
        }
        line = json.dumps(record, ensure_ascii=False, default=str) + "\n"
        with _lock:
            try:
                if self.path.exists() and self.path.stat().st_size + len(line) > self.max_bytes:
                    os.replace(self.path, self.path.with_suffix(self.path.suffix + ".1"))
            except OSError:
                pass
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(line)


def tail_text(text: str, limit: int = 4000) -> str:
    """Bounded, redacted tail of a command's output."""
    text = SECRET_VALUE.sub("[REDACTED]", text)
    return text if len(text) <= limit else "…" + text[-limit:]
