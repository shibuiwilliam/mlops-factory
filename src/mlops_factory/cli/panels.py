"""Which commands are for using the factory and which are for building it (K04, ADR-0066).

`factory --help` shows two panels. Command names do not change: the Makefile, the hooks, the manuals and the
task definitions call them by name. `DEV_COMMANDS` is the one list of development commands that exist today;
`PLANNED_COMMANDS` places the commands the M7, M11 and M15 tasks add. Every other top-level command is a use
command. A command of a module of `cli/commands/` is in neither list: its module declares the panel (H22).
"""

from __future__ import annotations

from collections.abc import Mapping

import typer

USE_PANEL = "利用（動かす・使う）"
DEV_PANEL = "開発（この工場自体を作る・検証する）"
DECLARABLE: dict[str, str] = {"use": USE_PANEL, "dev": DEV_PANEL}
"""The values of `PANEL` in a command module (`cli/commands/`)."""

DEV_COMMANDS: frozenset[str] = frozenset(
    {
        "check",  # format, lint, types, schema drift, fast tests
        "verify",  # a task's verification and its evidence record
        "task",  # task definitions, claims, status
        "snapshot",  # the source snapshot digest
        "schema",  # JSON Schema export and drift check
        "fixtures",  # seed-fixed fixtures
        "scenarios",  # failure-injection catalog and the crash matrix
        "failures",  # recorded failures and their regressions
        "trace",  # the bounded trace of a task's development loop
        "loop",  # the bounded development loop
        "factory-loop",  # the factory-improvement loop
    }
)


PLANNED_COMMANDS: dict[str, str] = {
    "temporal": USE_PANEL,  # start | stop | status of the local Temporal server (M7, J01)
    "tune": USE_PANEL,  # run | status | report of hyperparameter searches (M7, N03)
    "console": USE_PANEL,  # serve the management console (M7, Y01)
    "console-check": DEV_PANEL,  # tsc, eslint, vitest, build of the frontend (M7, Y02)
    "console-e2e": DEV_PANEL,  # the real-browser tests of the console (M7, Y06)
    "quick": USE_PANEL,  # run | list | show | report of Quick modeling on a local table (M11, A06)
    "agents": DEV_PANEL,  # render | render --check of CLAUDE.md, AGENTS.md from one source (M15, G11)
}
"""Commands that later tasks register (docs/dev/plan/m7.md), with the panel each belongs to. A name here
need not exist yet; once it is registered it lands in this panel without another edit. Registering a
command does not require this list: an unlisted command is a use command."""

_DEV_NAMES: frozenset[str] = DEV_COMMANDS | {n for n, p in PLANNED_COMMANDS.items() if p == DEV_PANEL}


def _name(command_name: str | None, callback_name: str) -> str:
    return (command_name or callback_name).lower().replace("_", "-")


def panel_of(name: str) -> str:
    return DEV_PANEL if name in _DEV_NAMES else USE_PANEL


def assign(app: typer.Typer, declared: Mapping[str, str] | None = None) -> dict[str, str]:
    """Put every top-level command and command group into its panel; returns {name: panel}.

    `declared` is {name: panel} of the commands of `cli/commands/` modules (`cli.discovery`). It cannot move a
    name of the lists above to the other panel."""
    discovered: dict[str, str] = {_name(n, ""): p for n, p in (declared or {}).items()}
    listed = DEV_COMMANDS | set(PLANNED_COMMANDS)
    moved = sorted(n for n, p in discovered.items() if n in listed and panel_of(n) != p)
    if moved:
        raise ValueError(f"cli/panels.py puts these commands into another panel: {', '.join(moved)}")

    def of(name: str) -> str:
        return discovered.get(name) or panel_of(name)

    out: dict[str, str] = {}
    # the panel that holds the first listed command is printed first: use commands come first
    app.registered_commands.sort(
        key=lambda c: of(_name(c.name, getattr(c.callback, "__name__", ""))) != USE_PANEL
    )
    app.registered_groups.sort(
        key=lambda g: (
            of(_name(g.name or (g.typer_instance.info.name if g.typer_instance else None), "")) != USE_PANEL
        )
    )
    for cmd in app.registered_commands:
        name = _name(cmd.name, getattr(cmd.callback, "__name__", ""))
        cmd.rich_help_panel = out[name] = of(name)
    for group in app.registered_groups:
        info = group.typer_instance.info if group.typer_instance else None
        name = _name(group.name or (info.name if info else None), "")
        group.rich_help_panel = out[name] = of(name)
    return out
