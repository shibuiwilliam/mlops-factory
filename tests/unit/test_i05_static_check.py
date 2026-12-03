"""I05: `factory check --static` (no pytest) and the regression tasks that pair it with the full pytest run.

S1 runs `factory check` through its real entry with the step runner replaced by a recorder, so nothing
is executed: it asserts which steps are issued, in which order, and that no pytest argv is among them
when `--static` is given (and that the old five steps are unchanged when it is not). The type-check step is
`ty` since I11 (ADR-0078; it was `mypy`), in the same position.

S2 reads the real `tasks/T12..T18.yaml` (not a copy): a regression task must run the static check and
the full pytest once each, and together they must cover what the earlier definition covered (the
`factory check` pytest step on tests/unit and tests/property, plus the full run), under the same marker
expression. If S2 fails after an edit of a regression task, `tasks/<ID>.yaml` is what is out of line.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import typer
from typer.testing import CliRunner

from mlops_factory.cli import main as cli
from mlops_factory.contracts.tasks import TaskSpec, VerifyCommand
from mlops_factory.harness.tasks import _argv, load_task

ROOT = Path(__file__).resolve().parents[2]
REGRESSIONS = ("T12", "T13", "T14", "T15", "T16", "T17", "T18")
OFFLINE_MARKERS = "not network and not real_claude and not isolated"
# the tiers the pytest step of `factory check` ran before `--static` existed
CHECK_TIERS = ("tests/unit", "tests/property")

Recorded = list[tuple[str, list[str]]]


def _record_steps(monkeypatch: pytest.MonkeyPatch, **options: object) -> tuple[Recorded, int]:
    """Call `factory check` with the runner replaced; return the (name, argv) issued and the exit code."""
    issued: Recorded = []

    def fake(name: str, argv: list[str], root: Path) -> tuple[str, int, float, str]:
        issued.append((name, list(argv)))
        return name, 0, 0.0, ""

    monkeypatch.setattr(cli, "_run_check", fake)
    with pytest.raises(typer.Exit) as exc:
        cli.check(**options)  # type: ignore[arg-type]
    return issued, exc.value.exit_code


def _runs_pytest(argv: list[str]) -> bool:
    return "pytest" in argv


# ------------------------------------------------------------------ S1


def test_static_runs_format_lint_types_and_schema_and_no_pytest(monkeypatch: pytest.MonkeyPatch) -> None:
    issued, code = _record_steps(monkeypatch, workers="8", static=True, fast=False)
    assert code == 0
    assert [n for n, _ in issued] == ["ruff-format", "ruff-lint", "ty", "schema-drift"]
    assert not any(_runs_pytest(a) for _, a in issued)
    by_name = dict(issued)
    assert by_name["ruff-format"][1:3] == ["format", "--check"]
    assert by_name["ruff-lint"][1] == "check"
    assert Path(by_name["ty"][0]).name == "ty" and by_name["ty"][1] == "check"
    assert by_name["schema-drift"][-4:-1] == ["schema", "check", "--tmp"]


def test_static_with_fast_still_skips_only_the_type_check(monkeypatch: pytest.MonkeyPatch) -> None:
    issued, _ = _record_steps(monkeypatch, workers="8", static=True, fast=True)
    assert [n for n, _ in issued] == ["ruff-format", "ruff-lint", "schema-drift"]
    assert not any(_runs_pytest(a) for _, a in issued)


def test_static_ignores_workers(monkeypatch: pytest.MonkeyPatch) -> None:
    many, _ = _record_steps(monkeypatch, workers="8", static=True, fast=False)
    other, _ = _record_steps(monkeypatch, workers="auto", static=True, fast=False)
    # the temporary directory of the schema step differs between calls; everything else is identical
    without_schema = [[(n, a) for n, a in run if n != "schema-drift"] for run in (many, other)]
    assert without_schema[0] == without_schema[1]
    assert not any(tok in ("8", "-n") for _, a in many for tok in a)


def test_without_the_flag_the_five_steps_and_the_pytest_command_are_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    issued, _ = _record_steps(monkeypatch, workers="8", static=False, fast=False)
    assert [n for n, _ in issued] == ["ruff-format", "ruff-lint", "ty", "schema-drift", "pytest-fast"]
    argv = dict(issued)["pytest-fast"]
    assert argv[1:] == [
        "-m",
        "pytest",
        "-q",
        "-n",
        "8",
        "-m",
        OFFLINE_MARKERS,
        "tests/unit",
        "tests/property",
    ]
    fast, _ = _record_steps(monkeypatch, workers="8", static=False, fast=True)
    assert [n for n, _ in fast] == ["ruff-format", "ruff-lint", "schema-drift", "pytest-fast"]


def test_the_default_of_the_flag_is_off_and_a_failing_step_still_fails_the_static_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    issued: Recorded = []

    def fake(name: str, argv: list[str], root: Path) -> tuple[str, int, float, str]:
        issued.append((name, argv))
        return name, (1 if name == "ruff-lint" else 0), 0.0, "boom"

    monkeypatch.setattr(cli, "_run_check", fake)
    with pytest.raises(typer.Exit) as exc:
        cli.check(workers="8", static=True, fast=False)
    assert exc.value.exit_code == cli.EXIT_FAIL
    assert [n for n, _ in issued] == ["ruff-format", "ruff-lint", "ty", "schema-drift"]


def test_the_command_line_has_the_flag_and_says_that_pytest_did_not_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    issued: Recorded = []

    def fake(name: str, argv: list[str], root: Path) -> tuple[str, int, float, str]:
        issued.append((name, argv))
        return name, 0, 0.0, ""

    monkeypatch.setattr(cli, "_run_check", fake)
    runner = CliRunner()
    helped = runner.invoke(cli.app, ["check", "--help"], terminal_width=200)
    assert "--static" in helped.output
    static = runner.invoke(cli.app, ["check", "--static", "--workers", "8"])
    assert static.exit_code == 0
    assert not any(_runs_pytest(a) for _, a in issued)
    assert "pytest was not run" in static.output
    issued.clear()
    plain = runner.invoke(cli.app, ["check", "--workers", "8"])
    assert plain.exit_code == 0
    assert any(n == "pytest-fast" for n, _ in issued)
    assert "pytest was not run" not in plain.output


# ------------------------------------------------------------------ S2


def _covers(target: str, tier: str) -> bool:
    return target == tier or tier.startswith(target.rstrip("/") + "/")


def _commands(spec: TaskSpec) -> tuple[list[VerifyCommand], list[VerifyCommand]]:
    pytests = [c for c in spec.verify_commands if c.kind == "pytest"]
    checks = [c for c in spec.verify_commands if c.kind == "factory" and "check" in c.args]
    return pytests, checks


def _marker_of(argv: list[str]) -> str:
    """The expression after the last `-m` that is followed by a marker expression (not `-m pytest`)."""
    position = max(i for i, tok in enumerate(argv) if tok == "-m" and argv[i + 1] != "pytest")
    return argv[position + 1]


def _pytest_targets(cmd: VerifyCommand) -> list[str]:
    return [a for a in cmd.args if a == "tests" or a.startswith("tests/")]


@pytest.mark.parametrize("task_id", REGRESSIONS)
def test_a_regression_task_runs_the_static_check_and_one_full_pytest_run(task_id: str) -> None:
    hint = (
        f"tasks/{task_id}.yaml is out of line with I05: "
        "it needs `check --static --workers N` and one pytest run of `tests`"
    )
    spec = load_task(ROOT, task_id)
    assert spec.kind == "regression", hint
    pytests, checks = _commands(spec)

    assert len(pytests) == 1, hint
    assert len(checks) == 1, hint
    full, check = pytests[0], checks[0]

    # one run of the whole suite, offline default markers, no deselection of any kind
    assert _pytest_targets(full) == ["tests"], hint
    assert full.explicit_markers == [], hint
    assert "-m" not in full.args, hint
    assert full.args[0] == "-n" and full.args[1].isdigit() and int(full.args[1]) >= 1, hint

    # the factory command is the static check only; `--fast` would drop the type check
    assert "--static" in check.args, hint
    assert "--fast" not in check.args, hint
    assert check.args[0] == "check", hint

    # the pytest run covers every tier the pytest step of `factory check` used to run
    for tier in CHECK_TIERS:
        assert (ROOT / tier).is_dir(), tier
        assert any(_covers(t, tier) for t in _pytest_targets(full)), f"{tier} is not run by {task_id}; {hint}"


@pytest.mark.parametrize("task_id", REGRESSIONS)
def test_the_marker_expression_is_the_same_for_the_full_run_and_the_old_check_step(
    task_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = load_task(ROOT, task_id)
    full = _commands(spec)[0][0]
    harness_marker = _marker_of(_argv(full, None))

    issued, _ = _record_steps(monkeypatch, workers="8", static=False, fast=False)
    check_marker = _marker_of(dict(issued)["pytest-fast"])

    assert harness_marker == check_marker == OFFLINE_MARKERS


def test_the_definition_before_i05_is_what_the_new_one_replaces() -> None:
    """The last regression run under the old definition (T11): its two commands ran the tiers twice.

    This pins the reference: the scope the new definitions must keep is the union of what T11's two
    commands covered, which is the whole `tests` tree (the unit and property tiers are inside it).
    """
    spec = load_task(ROOT, "T11")
    pytests, checks = _commands(spec)
    assert len(pytests) == 1 and len(checks) == 1
    assert _pytest_targets(pytests[0]) == ["tests"]
    assert "--static" not in checks[0].args
    assert set(CHECK_TIERS) <= {f"tests/{p.name}" for p in (ROOT / "tests").iterdir() if p.is_dir()}
