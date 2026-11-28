"""H13-S1: a regression task's shared verify deadline is 3600 s, a feature task's 1800 s, and an
explicit `timeout` argument wins over both. The tests never wait: `subprocess.run` and the clock
are replaced by fakes that record what verify hands over."""

from __future__ import annotations

import subprocess
import time
import types
from pathlib import Path
from typing import Any

import pytest
import yaml

from mlops_factory.harness import tasks as tasks_mod
from mlops_factory.harness.tasks import (
    DEFAULT_VERIFY_TIMEOUT,
    REGRESSION_VERIFY_TIMEOUT,
    planned_tasks,
    verify,
    verify_timeout_for,
)


def _spec(tid: str, kind: str, n_commands: int = 1) -> dict[str, object]:
    return {
        "schema_version": "factory.task/v1",
        "id": tid,
        "title": "t",
        "milestone": "M0",
        "depends_on": [],
        "kind": kind,
        "status": "todo",
        "owner_role": "agent",
        "allowed_paths": ["src/**"],
        "inputs": [],
        "outputs": ["x"],
        "acceptance_scenarios": [
            {"id": f"{tid}-S1", "description": "d", "checks": ["tests/test_t.py::test_ok"]}
        ],
        "verify_commands": [
            {"name": f"lint-{i}", "kind": "ruff", "args": ["check", "src"]} for i in range(n_commands)
        ],
        "protected_digests": {},
    }


def _project(tmp_path: Path, kind: str, n_commands: int = 1) -> Path:
    root = tmp_path / "p"
    (root / "tasks").mkdir(parents=True)
    (root / "tests").mkdir()
    (root / "docs/dev/plan").mkdir(parents=True)
    (root / "docs/dev/plan/m0.md").write_text("# M0\n\n## T01: first\n")
    (root / "pyproject.toml").write_text('[project]\nname="p"\n[tool.mlops-factory]\nroot = true\n')
    (root / "tests/test_t.py").write_text("def test_ok(): assert True\n")
    (root / "tasks/T01.yaml").write_text(yaml.safe_dump(_spec("T01", kind, n_commands), sort_keys=False))
    return root


class _Clock:
    """A monotonic clock that only moves when a fake command 'runs'."""

    def __init__(self) -> None:
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now


@pytest.fixture
def fake_run(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Replace subprocess.run and the clock of the harness module; record each `timeout` handed over."""
    clock = _Clock()
    state: dict[str, Any] = {
        "timeouts": [],
        "elapse": 0.0,
        "expire": False,
        "clock": clock,
        "partial": b"partial output",
    }

    def run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        state["timeouts"].append(kwargs["timeout"])
        clock.now += state["elapse"]
        if state["expire"]:
            raise subprocess.TimeoutExpired(argv, kwargs["timeout"], output=state["partial"])
        return subprocess.CompletedProcess(argv, 0, stdout="ok\n", stderr="")

    # a namespace in place of the module, so the snapshot's own git calls keep the real subprocess.run
    monkeypatch.setattr(
        tasks_mod,
        "subprocess",
        types.SimpleNamespace(run=run, TimeoutExpired=subprocess.TimeoutExpired),
    )
    monkeypatch.setattr(
        tasks_mod,
        "time",
        types.SimpleNamespace(monotonic=clock.monotonic, perf_counter=time.perf_counter),
    )
    return state


def test_deadline_constants_and_kind_lookup() -> None:
    assert DEFAULT_VERIFY_TIMEOUT == 1800.0
    assert REGRESSION_VERIFY_TIMEOUT == 3600.0
    assert verify_timeout_for("regression") == 3600.0
    assert verify_timeout_for("feature") == 1800.0
    assert verify_timeout_for("") == 1800.0
    assert verify_timeout_for("Regression") == 1800.0  # exact kind only
    assert verify_timeout_for("anything-else") == 1800.0


def test_regression_task_without_timeout_gets_3600(tmp_path: Path, fake_run: dict[str, Any]) -> None:
    root = _project(tmp_path, "regression")
    verify(root, "T01")
    assert fake_run["timeouts"] == [pytest.approx(3600.0)]


def test_feature_task_without_timeout_gets_1800(tmp_path: Path, fake_run: dict[str, Any]) -> None:
    root = _project(tmp_path, "feature")
    verify(root, "T01")
    assert fake_run["timeouts"] == [pytest.approx(1800.0)]


@pytest.mark.parametrize("kind", ["regression", "feature"])
def test_explicit_timeout_wins_for_both_kinds(tmp_path: Path, fake_run: dict[str, Any], kind: str) -> None:
    root = _project(tmp_path, kind)
    verify(root, "T01", timeout=8)
    assert fake_run["timeouts"] == [pytest.approx(8.0)]
    # an explicit value larger than the default is honoured too, for a feature task
    fake_run["timeouts"].clear()
    verify(root, "T01", timeout=5000)
    assert fake_run["timeouts"] == [pytest.approx(5000.0)]


@pytest.mark.parametrize(
    ("kind", "explicit", "expected"),
    [
        ("regression", None, "3600s"),
        ("feature", None, "1800s"),
        ("regression", 8, "8s"),
        ("feature", 8, "8s"),
        ("feature", 2.5, "2.5s"),
        ("regression", 90.0, "90s"),
    ],
)
def test_timeout_note_names_the_effective_deadline(
    tmp_path: Path, fake_run: dict[str, Any], kind: str, explicit: float | None, expected: str
) -> None:
    root = _project(tmp_path, kind)
    fake_run["expire"] = True
    out = verify(root, "T01") if explicit is None else verify(root, "T01", timeout=explicit)
    (cmd,) = out.record.commands
    assert cmd.exit_code == 124
    assert f"the verify deadline of {expected} was reached" in (cmd.output_tail or "")
    assert ".0s" not in (cmd.output_tail or "")
    assert "partial output" in (cmd.output_tail or "")


def test_not_started_note_names_the_effective_deadline(tmp_path: Path, fake_run: dict[str, Any]) -> None:
    root = _project(tmp_path, "regression", n_commands=2)
    fake_run["elapse"] = 4000.0  # the first command alone overruns the 3600 s regression deadline
    out = verify(root, "T01")
    first, second = out.record.commands
    assert first.exit_code == 0
    assert second.exit_code == 124
    assert "not started: the verify deadline of 3600s was reached" in (second.output_tail or "")
    assert len(fake_run["timeouts"]) == 1  # the second command was never launched


def test_one_shared_deadline_for_all_commands(tmp_path: Path, fake_run: dict[str, Any]) -> None:
    root = _project(tmp_path, "regression", n_commands=3)
    fake_run["elapse"] = 1000.0
    verify(root, "T01")
    first, second, third = fake_run["timeouts"]
    assert first == pytest.approx(3600.0)
    assert second == pytest.approx(2600.0)
    assert third == pytest.approx(1600.0)
    assert first > second > third  # the commands share one deadline, not 3600 s each


def test_shared_deadline_also_holds_for_an_explicit_timeout(tmp_path: Path, fake_run: dict[str, Any]) -> None:
    root = _project(tmp_path, "feature", n_commands=2)
    fake_run["elapse"] = 3.0
    verify(root, "T01", timeout=10)
    first, second = fake_run["timeouts"]
    assert first == pytest.approx(10.0)
    assert second == pytest.approx(7.0)


def _long_partial(fake_run: dict[str, Any], length: int = 5000) -> str:
    """Make the fake command time out after `length` characters of partial output (a long pytest run)."""
    partial = "." * length
    fake_run["expire"] = True
    fake_run["partial"] = partial.encode()
    return partial


@pytest.mark.parametrize(("kind", "expected"), [("regression", "3600s"), ("feature", "1800s")])
def test_timeout_note_survives_a_long_partial_output(
    tmp_path: Path, fake_run: dict[str, Any], kind: str, expected: str
) -> None:
    root = _project(tmp_path, kind)
    partial = _long_partial(fake_run)
    out = verify(root, "T01")
    (cmd,) = out.record.commands
    tail = cmd.output_tail or ""
    assert cmd.exit_code == 124
    assert f"the verify deadline of {expected} was reached" in tail
    assert tail.endswith(f"the verify deadline of {expected} was reached")
    assert tail.startswith("…")  # the long output was cut at its start, not at the note
    # tail_text keeps at most 1500 characters plus the one-character ellipsis
    assert len(tail) <= 1500 + 1
    assert len(partial) > 1500


def test_timeout_log_file_keeps_the_whole_partial_output_and_the_note(
    tmp_path: Path, fake_run: dict[str, Any]
) -> None:
    root = _project(tmp_path, "regression")
    partial = _long_partial(fake_run)
    out = verify(root, "T01")
    (cmd,) = out.record.commands
    assert cmd.log_ref is not None
    text = (root / cmd.log_ref).read_text(encoding="utf-8")
    assert text.startswith(partial)
    assert text.endswith("timeout: the verify deadline of 3600s was reached")
    assert text.count(".") == len(partial)  # nothing of the partial output was dropped


def test_planned_tasks_orders_milestones_numerically_and_ignores_other_files(tmp_path: Path) -> None:
    plan = tmp_path / "docs/dev/plan"
    plan.mkdir(parents=True)
    (plan / "m10.md").write_text("# M10\n\n## C10: ten\n")
    (plan / "m2.md").write_text("# M2\n\n## A02: two\n")
    (plan / "m9.md").write_text("# M9\n\n## B09: nine\n\n## B19: nine again\n")
    (plan / "m10-notes.md").write_text("## D10: notes must not count\n")
    (plan / "mx.md").write_text("## E00: not a milestone\n")
    (plan / "m1.md.bak").write_text("## F01: backup\n")
    rows = planned_tasks(tmp_path)
    assert rows == [
        ("A02", "two", "m2.md"),
        ("B09", "nine", "m9.md"),
        ("B19", "nine again", "m9.md"),
        ("C10", "ten", "m10.md"),
    ]
