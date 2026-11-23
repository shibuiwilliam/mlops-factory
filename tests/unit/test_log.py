"""H01: structured logs are bounded and redact secrets."""

from __future__ import annotations

import json
from pathlib import Path

from mlops_factory.obs.log import JsonlLogger, redact, tail_text


def test_secret_keys_and_values_are_redacted(tmp_path: Path) -> None:
    log = JsonlLogger(tmp_path / "a.jsonl")
    log.log(
        "call", api_key="abc", headers={"Authorization": "Bearer x"}, note="token sk-ant-0123456789abcdef"
    )
    rec = json.loads((tmp_path / "a.jsonl").read_text())
    assert rec["api_key"] == "[REDACTED]" and rec["headers"]["Authorization"] == "[REDACTED]"
    assert "sk-ant" not in rec["note"]


def test_log_rotates_instead_of_growing(tmp_path: Path) -> None:
    log = JsonlLogger(tmp_path / "b.jsonl", max_bytes=2000)
    for i in range(200):
        log.log("tick", i=i, pad="x" * 50)
    assert (tmp_path / "b.jsonl").stat().st_size <= 2000
    assert (tmp_path / "b.jsonl.1").exists()


def test_long_values_and_outputs_are_truncated() -> None:
    assert len(redact("y" * 10_000)) < 2100
    assert len(tail_text("z" * 10_000, 100)) == 101
