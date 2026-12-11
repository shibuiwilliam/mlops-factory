"""K04 (ADR-0066): `factory --help` and `make help` separate use commands from development commands."""

from __future__ import annotations

import subprocess
from pathlib import Path

import typer
from typer.testing import CliRunner

from mlops_factory.cli import panels
from mlops_factory.cli.discovery import register_commands
from mlops_factory.cli.main import app

ROOT = Path(__file__).resolve().parents[2]

# the 42 top-level names the Makefile, hooks, manuals and task definitions call (they must not change)
COMMAND_NAMES = frozenset(
    {
        "abtest", "acceptance", "batch", "bench", "candidate", "check", "dashboard", "data", "db", "demo",
        "doctor", "drift", "eval", "events", "experiment", "explain", "factory-loop", "failures", "feedback",
        "fetch", "fixtures", "lineage", "loop", "mlflow", "ops", "permit", "pipeline", "reconcile", "release",
        "report", "resume", "review", "scenarios", "schema", "serve", "setup", "smoke", "snapshot", "stop",
        "task", "trace", "verify",
    }
)  # fmt: skip


def _by_name() -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for cmd in app.registered_commands:
        out[panels._name(cmd.name, cmd.callback.__name__ if cmd.callback else "")] = cmd.rich_help_panel
    for group in app.registered_groups:
        info = group.typer_instance.info if group.typer_instance else None
        out[panels._name(group.name or (info.name if info else None), "")] = group.rich_help_panel
    return out


def _discovered() -> dict[str, str]:
    """{name: panel} of what the modules of `cli/commands/` add, with the panel each declares (H22)."""
    return {panels._name(n, ""): p for n, p in register_commands(typer.Typer()).items()}


def test_every_command_has_a_panel() -> None:
    by_name = _by_name()
    missing = sorted(n for n, p in by_name.items() if p not in {panels.USE_PANEL, panels.DEV_PANEL})
    assert not missing, f"commands without a panel: {missing}"


def test_dev_commands_are_not_in_the_user_panel() -> None:
    by_name = _by_name()
    in_dev = {n for n, p in by_name.items() if p == panels.DEV_PANEL}
    planned_dev = {n for n, p in panels.PLANNED_COMMANDS.items() if p == panels.DEV_PANEL}
    discovered_dev = {n for n, p in _discovered().items() if p == panels.DEV_PANEL}
    # the development panel holds DEV_COMMANDS plus the planned development commands that exist by now,
    # plus the commands of modules that declare it
    assert in_dev == set(panels.DEV_COMMANDS) | (planned_dev & set(by_name)) | discovered_dev
    assert set(by_name) >= panels.DEV_COMMANDS, "DEV_COMMANDS names a command that does not exist"
    for name in ("task", "verify", "snapshot", "trace", "failures", "scenarios", "factory-loop", "loop"):
        assert by_name[name] == panels.DEV_PANEL, name
    for name in ("serve", "demo", "release", "permit", "acceptance", "doctor", "setup", "fetch", "stop"):
        assert by_name[name] == panels.USE_PANEL, name


def test_command_names_are_unchanged() -> None:
    # the 42 names stay; the only additions are the planned M7 commands (H09), once a task registers them
    names = set(_by_name())
    assert names >= COMMAND_NAMES
    assert names - COMMAND_NAMES - set(_discovered()) <= set(panels.PLANNED_COMMANDS)


# ----- H09-S4: the planned M7 commands have a panel before they exist and keep it once registered

PLANNED_USE = {"temporal", "tune", "console", "quick"}  # quick: M11 (A06)
PLANNED_DEV = {"console-check", "console-e2e", "agents"}  # agents: M15 (G11)


def _throwaway_app(*names: str) -> typer.Typer:
    """A Typer app with a command per name (a function named like the command, `-` as `_`)."""
    demo = typer.Typer()
    for name in names:

        def _fn() -> None:
            pass

        _fn.__name__ = name.replace("-", "_")
        demo.command(name)(_fn)
    return demo


def test_quick_is_a_use_command_once_it_is_mounted() -> None:
    # A06: `factory quick` (run, list, show, report) is for using the factory: it lands in the use panel
    from mlops_factory.quick.cli import quick_app

    demo = typer.Typer()
    demo.add_typer(quick_app, name="quick")
    assert panels.assign(demo) == {"quick": panels.USE_PANEL}
    assert panels.PLANNED_COMMANDS["quick"] == panels.USE_PANEL
    assert "quick" not in panels.DEV_COMMANDS and panels.panel_of("quick") == panels.USE_PANEL
    # the real app: once `cli/main.py` mounts it, its panel is the use panel (and it is a planned name)
    by_name = _by_name()
    assert "quick" not in by_name or by_name["quick"] == panels.USE_PANEL


def test_planned_commands_cover_the_new_names_with_the_right_panel() -> None:
    assert {n for n, p in panels.PLANNED_COMMANDS.items() if p == panels.USE_PANEL} == PLANNED_USE
    assert {n for n, p in panels.PLANNED_COMMANDS.items() if p == panels.DEV_PANEL} == PLANNED_DEV
    for name, panel in panels.PLANNED_COMMANDS.items():
        assert panels.panel_of(name) == panel, name


def test_a_planned_name_that_is_not_registered_is_allowed() -> None:
    # the real app may lack any planned name (a later task registers it); one that exists is in its panel
    by_name = _by_name()
    for name, panel in panels.PLANNED_COMMANDS.items():
        assert name not in by_name or by_name[name] == panel, name
    assert all(p in {panels.USE_PANEL, panels.DEV_PANEL} for p in by_name.values())
    # assigning panels to an app that lacks every planned name neither fails nor invents commands
    demo = _throwaway_app("serve", "verify")
    assert panels.assign(demo) == {"serve": panels.USE_PANEL, "verify": panels.DEV_PANEL}


def test_a_planned_command_lands_in_its_panel_once_registered() -> None:
    demo = _throwaway_app(
        "console-e2e", "serve", "temporal", "console-check", "tune", "console", "check", "quick", "agents"
    )
    placed = panels.assign(demo)
    assert {n for n, p in placed.items() if p == panels.DEV_PANEL} == PLANNED_DEV | {"check"}
    assert {n for n, p in placed.items() if p == panels.USE_PANEL} == PLANNED_USE | {"serve"}
    by_name = {c.name: c.rich_help_panel for c in demo.registered_commands}
    assert by_name["console-e2e"] == panels.DEV_PANEL and by_name["temporal"] == panels.USE_PANEL
    # use commands are listed first, so that the use panel is printed first
    order = [c.rich_help_panel for c in demo.registered_commands]
    assert order == sorted(order, key=lambda p: p != panels.USE_PANEL)


def test_a_planned_command_group_lands_in_its_panel_once_registered() -> None:
    group_app = typer.Typer()
    sub = typer.Typer()

    @sub.command("status")
    def _status() -> None:
        pass

    group_app.add_typer(sub, name="temporal")
    group_app.add_typer(typer.Typer(), name="console-check")
    placed = panels.assign(group_app)
    assert placed == {"temporal": panels.USE_PANEL, "console-check": panels.DEV_PANEL}


def test_no_command_is_both_use_and_dev() -> None:
    planned_dev = {n for n, p in panels.PLANNED_COMMANDS.items() if p == panels.DEV_PANEL}
    planned_use = set(panels.PLANNED_COMMANDS) - planned_dev
    assert not planned_dev & planned_use
    assert not planned_use & panels.DEV_COMMANDS, "a planned use command is also a development command"
    for name in set(panels.PLANNED_COMMANDS) | panels.DEV_COMMANDS:
        assert panels.panel_of(name) in {panels.USE_PANEL, panels.DEV_PANEL}
    assert {n for n in planned_dev | panels.DEV_COMMANDS if panels.panel_of(n) != panels.DEV_PANEL} == set()
    assert {n for n in planned_use if panels.panel_of(n) != panels.USE_PANEL} == set()
    assert set(panels.PLANNED_COMMANDS).isdisjoint(COMMAND_NAMES), "a planned name is already registered"


def test_help_shows_both_panels_use_first() -> None:
    result = CliRunner().invoke(app, ["--help"])
    assert result.exit_code == 0
    text = result.output
    assert panels.USE_PANEL in text and panels.DEV_PANEL in text
    assert text.index(panels.USE_PANEL) < text.index(panels.DEV_PANEL)
    # a development command appears under the development panel, a use command under the use panel
    assert text.index(panels.USE_PANEL) < text.index(" serve ") < text.index(panels.DEV_PANEL)
    assert text.index(panels.DEV_PANEL) < text.index(" verify ")


def test_make_help_is_split() -> None:
    out = subprocess.run(["make", "-s", "help"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    use, dev = out.index("利用"), out.index("開発")
    assert use < dev
    use_part, dev_part = out[use:dev], out[dev:]
    assert all(w in use_part for w in ("doctor", "setup", "demo", "acceptance", "stop"))
    assert all(w in dev_part for w in ("check", "test", "verify", "done", "status", "loop"))
    assert not any(w in use_part for w in ("verify", "done", "loop"))
    assert not any(w in dev_part for w in ("demo", "acceptance", "doctor"))
