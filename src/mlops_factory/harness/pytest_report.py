"""Pytest plugin: write {nodeid: outcome} for the evidence harness (H01).

Loaded with `-p mlops_factory.harness.pytest_report --factory-report=PATH`.
Works with pytest-xdist because reports are aggregated on the controller.
A test counts as passed only if setup, call and teardown all passed; skipped
or xfailed tests are recorded as such and never as passed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

_results: dict[str, str] = {}


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--factory-report", default=None, help="write JSON test outcomes here")


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    prev = _results.get(report.nodeid)
    if report.failed:
        _results[report.nodeid] = "failed" if report.when == "call" else "error"
    elif report.skipped:
        if prev not in ("failed", "error"):
            _results[report.nodeid] = "xfailed" if hasattr(report, "wasxfail") else "skipped"
    elif report.when == "call" and prev is None:
        _results[report.nodeid] = "passed"


def pytest_sessionfinish(session: pytest.Session, exitstatus: Any) -> None:
    path = session.config.getoption("--factory-report")
    if path and not hasattr(session.config, "workerinput"):  # controller only
        Path(path).write_text(json.dumps({"exitstatus": int(exitstatus), "tests": _results}, indent=1))
