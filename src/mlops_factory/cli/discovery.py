"""Register the command modules of `cli/commands/` on the `factory` app (H22, ADR-0089 decision 5).

Only `.py` files inside that package are imported: no entry points, no paths from the environment, and no
leftover `.pyc` or built extension, which no commit holds. Each module declares the help panel of its commands
(`PANEL`), so `cli/panels.py` is not edited. A module only adds: changing a callback, a setting or a command
that exists refuses startup, and so does a name used twice (Typer would silently keep the last one), compared
as `cli/panels.py` reads names.
"""

from __future__ import annotations

import importlib
import inspect
import pkgutil
from collections.abc import Callable, Iterable, Iterator
from importlib.machinery import PathFinder
from pathlib import Path
from types import ModuleType

import typer
from typer.main import get_command_name, solve_typer_info_defaults

from mlops_factory.cli import commands, panels


class CommandModuleError(RuntimeError):
    """A command module that cannot be registered, or a command name used twice."""


def _load(name: str) -> ModuleType:
    return importlib.import_module(f"mlops_factory.cli.commands.{name}")


def _entries(app: typer.Typer) -> Iterator[tuple[str, typer.Typer | None]]:
    """(name, group) of everything one level below `app`, named as Typer will name it. The commands of an
    unnamed group are merged into its parent, as Typer does."""
    for command in app.registered_commands:
        yield command.name or get_command_name(getattr(command.callback, "__name__", "")), None
    for group in app.registered_groups:
        sub = group.typer_instance
        if sub is None:
            continue
        name = solve_typer_info_defaults(group).name
        if name:
            yield name, sub
        else:
            yield from _entries(sub)


def duplicate_names(app: typer.Typer, prefix: str = "") -> list[str]:
    """Command paths (`task done`) that two commands or groups of `app` claim, at any depth. `Task` and
    `task`, `dry_run` and `dry-run` are one name (`panels.assign` places them as one); both spellings are
    given."""
    seen: dict[str, str] = {}
    out: list[str] = []
    for name, group in _entries(app):
        key = panels._name(name, "")
        if key in seen:
            out += [prefix + name] if seen[key] == name else [prefix + seen[key], prefix + name]
        seen.setdefault(key, name)
        if group is not None:
            out += duplicate_names(group, f"{prefix}{name} ")
    return out


def _refuse_duplicates(app: typer.Typer, source: str) -> None:
    clashes = duplicate_names(app)
    if clashes:
        names = ", ".join(f"`factory {c}`" for c in sorted(set(clashes)))
        raise CommandModuleError(f"{source} registers a name that already exists: {names}")


def _unnamed_groups(app: typer.Typer) -> int:
    """Groups without a name of their own: Typer merges their commands (or names them from a callback), so
    `panels.assign` could not place them."""
    return sum(
        1
        for g in app.registered_groups
        if not (g.name or (g.typer_instance is not None and g.typer_instance.info.name))
    )


def _apps(app: typer.Typer) -> Iterator[typer.Typer]:
    """`app` and the Typer of every group below it."""
    yield app
    for group in app.registered_groups:
        if group.typer_instance is not None:
            yield from _apps(group.typer_instance)


def _settings(obj: object) -> tuple[int, dict[str, object]] | None:
    """Which Typer object it is and what is set on it. A Typer's two lists are compared entry by entry."""
    if obj is None:
        return None
    lists = ("registered_commands", "registered_groups")
    values: dict[str, object] = {
        k: dict(v) if isinstance(v, dict) else v for k, v in vars(obj).items() if k not in lists
    }
    return id(obj), values


def _snapshot(app: typer.Typer) -> Callable[[], list[object]]:
    """A reader of everything that decides how the commands `app` has now behave: callbacks, settings and the
    commands and groups themselves. What is added later is not read."""
    nodes = [(a, len(a.registered_commands), len(a.registered_groups)) for a in _apps(app)]

    def read() -> list[object]:
        return [
            (
                _settings(a),
                _settings(a.info),
                _settings(a.registered_callback),
                [_settings(c) for c in a.registered_commands[:commands_now]],
                [_settings(g) for g in a.registered_groups[:groups_now]],
            )
            for a, commands_now, groups_now in nodes
        ]

    return read


def _require_source(name: str, search: list[str], roots: list[Path]) -> None:
    """Refuse, before any of its code runs, what Python would import for `name` unless it is a `.py` file
    inside the package."""
    spec = PathFinder.find_spec(name, search)
    origin = Path(spec.origin) if spec is not None and spec.origin else None
    if (
        origin is None
        or origin.suffix != ".py"
        or not any(origin.resolve().is_relative_to(root.resolve()) for root in roots)
    ):
        raise CommandModuleError(f"cli/commands/{name} is not a .py file inside the package: {origin}")


def register_commands(
    app: typer.Typer,
    *,
    path: Iterable[str] | None = None,
    load: Callable[[str], ModuleType] = _load,
) -> dict[str, str]:
    """Import every command module in sorted order and let it register on `app`.

    Returns {command or group name: panel title} of what the modules added, for `panels.assign`. Call it
    after the app's own commands are registered, so that a clash with them is seen. `path` and `load` exist
    for tests (a fake package); the defaults reach `cli/commands/` only."""
    _refuse_duplicates(app, "cli/main.py")
    search = [str(p) for p in (commands.__path__ if path is None else path)]
    # the real package is one directory: an entry added to its `__path__` is outside it
    roots = [Path(inspect.getfile(commands)).parent] if path is None else [Path(p) for p in search]
    found = pkgutil.iter_modules(search)
    declared: dict[str, str] = {}
    for name in sorted(info.name for info in found if not info.name.startswith("_")):
        source = f"cli/commands/{name}"
        _require_source(name, search, roots)
        existing = _snapshot(app)
        was = existing()  # before the import: its module-level code may change what it can reach
        module = load(name)
        register = getattr(module, "register", None)
        if not callable(register):
            raise CommandModuleError(f"{source} has no `register(app)` function")
        panel = getattr(module, "PANEL", None)
        if not isinstance(panel, str) or panel not in panels.DECLARABLE:
            raise CommandModuleError(f'{source} must declare PANEL = "use" or PANEL = "dev"')
        before = {n for n, _ in _entries(app)}
        unnamed = _unnamed_groups(app)
        register(app)
        if existing() != was:
            raise CommandModuleError(f"{source} changes a callback, a setting or a command that exists")
        _refuse_duplicates(app, source)
        if _unnamed_groups(app) != unnamed:
            raise CommandModuleError(f"{source} adds a group without a name: use add_typer(..., name=...)")
        declared.update({n: panels.DECLARABLE[panel] for n, _ in _entries(app) if n not in before})
    return declared
