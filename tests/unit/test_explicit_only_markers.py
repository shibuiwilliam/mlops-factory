"""Paid and networked tests never run by accident (M4, 2026-11-17).

A plain `pytest tests` (no `-m`) used to run the `real_claude` tests and call the real Claude CLI.
The decision lives in tests/conftest.py; it is checked here without ever running a paid test.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _conftest():  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location("factory_tests_conftest", ROOT / "tests" / "conftest.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_explicit_only_markers_skip_without_a_marker_expression() -> None:
    reason = _conftest().explicit_only_reason
    assert reason("", {"real_claude", "process"}) is not None
    assert reason("  ", {"network"}) is not None
    assert reason("", {"process", "fast"}) is None
    # an expression decides on its own: `-m real_claude` runs them, the default excludes them
    assert reason("real_claude", {"real_claude"}) is None
    assert reason("not network and not real_claude", {"real_claude"}) is None


PROBE = """
import json, sys
import pytest


class Probe:
    rows = []

    def pytest_collection_finish(self, session):
        Probe.rows = [
            (i.nodeid, [m.kwargs.get("reason", "") for m in i.iter_markers("skip")]) for i in session.items
        ]


rc = pytest.main(["--collect-only", "-q", "-p", "no:xdist", *sys.argv[1:]], plugins=[Probe()])
print(json.dumps({"rc": int(rc), "rows": Probe.rows}))
"""


def test_plain_collection_marks_the_real_claude_tests_skipped() -> None:
    """Collect the real-Claude files without `-m` and read each item's skip markers after the
    conftest hook ran. `--collect-only` never runs a test, so this check can never call the CLI."""
    files = ["tests/integration/test_real_claude.py", "tests/integration/test_dev_loop_real.py"]
    out = subprocess.run(
        [sys.executable, "-c", PROBE, *files],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        env={"PATH": "/usr/bin:/bin", "FACTORY_NO_NETWORK": "1", "HOME": str(Path.home())},
    )
    result = json.loads(out.stdout.strip().splitlines()[-1])
    assert result["rc"] == 0 and len(result["rows"]) == 2, out.stderr[-2000:]
    assert all(reasons and "selected explicitly with -m" in reasons[0] for _n, reasons in result["rows"])


def test_a_task_can_select_only_the_isolated_marker() -> None:
    """Q02's verification runs the Docker tests explicitly; cost and network can never be selected."""
    import pytest
    from pydantic import ValidationError

    from mlops_factory.contracts.tasks import VerifyCommand
    from mlops_factory.harness.tasks import _argv

    cmd = VerifyCommand(name="iso", kind="pytest", explicit_markers=["isolated"], args=["tests/x.py"])
    argv = _argv(cmd, None)
    assert argv[argv.index("-m", argv.index("pytest")) + 1] == "isolated"
    default = _argv(VerifyCommand(name="d", kind="pytest", args=["tests/x.py"]), None)
    assert default[default.index("-m", default.index("pytest")) + 1].endswith("and not isolated")
    for bad in (["real_claude"], ["network"]):
        with pytest.raises(ValidationError):
            VerifyCommand(name="x", kind="pytest", explicit_markers=bad)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        VerifyCommand(name="x", kind="ruff", explicit_markers=["isolated"])
