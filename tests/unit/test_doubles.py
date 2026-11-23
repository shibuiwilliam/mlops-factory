"""H03: test doubles for time, tracking and child processes."""

from __future__ import annotations

import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

from mlops_factory.testing.doubles import FakeClock, FakeTracker, ResponseLost, TrackerDown
from mlops_factory.testing.procs import EXIT_DEVICE_ERROR

ROOT = Path(__file__).resolve().parents[2]


def test_fake_clock_advances_without_os_clock() -> None:
    clock = FakeClock(datetime(2026, 1, 1, tzinfo=UTC))
    clock.sleep(30)
    clock.suspend(hours=8)  # Mac asleep: nothing ran
    assert clock.now() == datetime(2026, 1, 1, 8, 0, 30, tzinfo=UTC)
    with pytest.raises(ValueError):
        FakeClock(datetime(2026, 1, 1))


def test_tracker_down_and_lost_response() -> None:
    tr = FakeTracker()
    tr.down = True
    with pytest.raises(TrackerDown):
        tr.create_run("e", {"factory.trial_key": "t1"})
    tr.down = False
    tr.lose_next_response = True
    with pytest.raises(ResponseLost):
        tr.create_run("e", {"factory.trial_key": "t1"})
    # the write was committed: reconciliation finds exactly one run by its tag
    assert len(tr.search_runs("factory.trial_key", "t1")) == 1


@pytest.mark.parametrize(
    ("behaviour", "code"), [("ok", 0), ("fail", 3), ("device_error", EXIT_DEVICE_ERROR), ("self_kill", -9)]
)
def test_child_behaviours_exit_codes(tmp_path: Path, behaviour: str, code: int) -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "mlops_factory.testing.procs", behaviour, "--workdir", str(tmp_path)],
        capture_output=True,
        timeout=120,
    )
    assert proc.returncode == code
    assert (tmp_path / "started").exists()


def test_tiers_select_layers_and_exclude_costly_markers() -> None:
    def collected(*args: str) -> int:
        out = subprocess.run(
            [sys.executable, "-m", "pytest", "--collect-only", "-q", *args],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=300,
        )
        return sum(1 for line in out.stdout.splitlines() if "::" in line)

    assert collected("-m", "fast", "tests/unit/test_log.py") == 3
    assert collected("-m", "fast", "tests/integration/test_claude_adapter.py") == 0
    assert collected("-m", "process", "tests/integration/test_claude_adapter.py") > 0
    assert collected("-m", "not network and not real_claude", "tests/integration/test_real_claude.py") == 0
