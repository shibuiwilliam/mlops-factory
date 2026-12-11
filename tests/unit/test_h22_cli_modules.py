"""H22 (ADR-0089 decision 5): a module put into `cli/commands/` adds a `factory` command without an edit of
`cli/main.py`; the other commands stay as they were; a name used twice refuses startup.

The discovery is driven with a fake package in tmp_path. The last tests start the real `factory` app in a
child process from a copy of the source tree with a module placed in its `cli/commands/`.
"""

from __future__ import annotations

import ast
import importlib
import json
import os
import py_compile
import shutil
import subprocess
import sys
import uuid
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import typer
from typer.testing import CliRunner

from mlops_factory.cli import commands, panels
from mlops_factory.cli.discovery import CommandModuleError, duplicate_names, register_commands

ROOT = Path(__file__).resolve().parents[2]
COMMANDS_DIR = ROOT / "src/mlops_factory/cli/commands"


def _command(name: str, *, exit_code: int = 0, panel: str = "use") -> str:
    return (
        "import typer\n"
        f"PANEL = {panel!r}\n"
        "def register(app: typer.Typer) -> None:\n"
        f"    @app.command({name!r})\n"
        "    def run() -> None:\n"
        f"        typer.echo('ran {name}')\n"
        f"        raise typer.Exit({exit_code})\n"
    )


def _group(name: str, *subcommands: str, panel: str = "use") -> str:
    body = "".join(f"    sub.command({s!r})(lambda: None)\n" for s in subcommands)
    return (
        "import typer\n"
        f"PANEL = {panel!r}\n"
        "def register(app: typer.Typer) -> None:\n"
        "    sub = typer.Typer()\n"
        f"{body}"
        f"    app.add_typer(sub, name={name!r})\n"
    )


def _fake_package(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **modules: str
) -> tuple[list[str], Callable[[str], ModuleType]]:
    """(path, load) of a new package with these modules."""
    package = f"h22_fake_{uuid.uuid4().hex}"
    directory = tmp_path / package
    directory.mkdir()
    (directory / "__init__.py").write_text("")
    for name, source in modules.items():
        (directory / f"{name}.py").write_text(source)
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    return [str(directory)], lambda name: importlib.import_module(f"{package}.{name}")


def _app() -> typer.Typer:
    """An app like main.py's: a command, a command named by its function, and a group."""
    app = typer.Typer()

    @app.command("doctor")
    def _doctor() -> None:
        typer.echo("doctor")

    @app.command()
    def dry_run() -> None:
        typer.echo("dry")

    group = typer.Typer()
    group.command("done")(lambda: None)
    app.add_typer(group, name="task")
    return app


# ----- registration


def test_modules_are_registered_in_sorted_order_and_run_with_their_exit_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, load = _fake_package(
        tmp_path,
        monkeypatch,
        zeta=_command("zeta"),
        alpha=_command("alpha", exit_code=69),
        middle=_group("tools", "list", "show", panel="dev"),
        _helper="raise AssertionError('a helper module is not a command module')\n",
    )
    app = _app()
    loaded: list[str] = []

    def recording(name: str) -> ModuleType:
        loaded.append(name)
        return load(name)

    declared = register_commands(app, path=path, load=recording)
    assert loaded == ["alpha", "middle", "zeta"]
    # what the modules added, in module order, each with its module's panel; the app's own are not in it
    assert list(declared.items()) == [
        ("alpha", panels.USE_PANEL),
        ("tools", panels.DEV_PANEL),
        ("zeta", panels.USE_PANEL),
    ]
    run = CliRunner().invoke(app, ["alpha"])
    assert (run.exit_code, run.output.strip()) == (69, "ran alpha")
    assert CliRunner().invoke(app, ["tools", "show"]).exit_code == 0
    assert CliRunner().invoke(app, ["doctor"]).output.strip() == "doctor"


def test_a_module_in_the_commands_package_is_found_without_arguments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    name = f"h22probe_{uuid.uuid4().hex}"
    (tmp_path / f"{name}.py").write_text(_command("h22-default"))
    monkeypatch.setattr(commands, "__path__", [str(tmp_path)])
    monkeypatch.setattr(commands, "__file__", str(tmp_path / "__init__.py"))
    importlib.invalidate_caches()
    app = _app()
    try:
        assert register_commands(app) == {"h22-default": panels.USE_PANEL}
        assert CliRunner().invoke(app, ["h22-default"]).output.strip() == "ran h22-default"
    finally:
        sys.modules.pop(f"mlops_factory.cli.commands.{name}", None)
        if hasattr(commands, name):
            delattr(commands, name)


def test_the_commands_package_has_one_directory() -> None:
    assert [Path(p).resolve() for p in commands.__path__] == [COMMANDS_DIR]


# ----- refusals


@pytest.mark.parametrize(
    ("modules", "clash"),
    [
        ({"a": _command("doctor")}, "factory doctor"),  # a command of main.py
        ({"a": _command("dry-run")}, "factory dry-run"),  # named by its function there
        ({"a": _command("task")}, "factory task"),  # a command against a group
        ({"a": _group("doctor", "x")}, "factory doctor"),  # a group against a command
        ({"a": _group("task", "x")}, "factory task"),  # a group against a group
        ({"a": _command("same"), "b": _command("same")}, "factory same"),  # two modules
        ({"a": _group("new", "x", "x")}, "factory new x"),  # inside a group
    ],
)
def test_a_name_used_twice_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, modules: dict[str, str], clash: str
) -> None:
    path, load = _fake_package(tmp_path, monkeypatch, **modules)
    with pytest.raises(CommandModuleError) as refused:
        register_commands(_app(), path=path, load=load)
    assert f"cli/commands/{max(modules)} " in str(refused.value)
    assert f"`{clash}`" in str(refused.value)


def test_the_commands_of_an_unnamed_group_count_in_the_parent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    merged = (
        "import typer\n"
        "PANEL = 'use'\n"
        "def register(app: typer.Typer) -> None:\n"
        "    sub = typer.Typer()\n"
        "    sub.command('doctor')(lambda: None)\n"
        "    sub.command('other')(lambda: None)\n"
        "    app.add_typer(sub)\n"
    )
    path, load = _fake_package(tmp_path, monkeypatch, a=merged)
    with pytest.raises(CommandModuleError, match="`factory doctor`"):
        register_commands(_app(), path=path, load=load)


def test_a_clash_among_the_apps_own_commands_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, load = _fake_package(tmp_path, monkeypatch)
    app = _app()
    assert duplicate_names(app) == []
    app.command("doctor")(lambda: None)
    assert duplicate_names(app) == ["doctor"]
    with pytest.raises(CommandModuleError, match=r"cli/main\.py.*`factory doctor`"):
        register_commands(app, path=path, load=load)


@pytest.mark.parametrize("source", ["x = 1\n", "register = 'not a function'\n"])
def test_a_module_without_register_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    path, load = _fake_package(tmp_path, monkeypatch, broken=source)
    with pytest.raises(CommandModuleError, match="cli/commands/broken has no `register"):
        register_commands(_app(), path=path, load=load)


def test_a_module_that_does_not_import_stops_startup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path, load = _fake_package(tmp_path, monkeypatch, broken="import h22_no_such_dependency\n")
    with pytest.raises(ModuleNotFoundError, match="h22_no_such_dependency"):
        register_commands(_app(), path=path, load=load)


# ----- panels


def test_the_declared_panel_places_commands_that_no_list_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # `H22_Raw` is shown by Typer verbatim and normalised by panels: the declared panel still applies
    path, load = _fake_package(
        tmp_path,
        monkeypatch,
        a=_command("h22-tool", panel="dev"),
        b=_group("h22-kit", "x", panel="dev"),
        c=_command("H22_Raw", panel="dev"),
        d=_command("h22-run", panel="use"),
    )
    app = _app()
    assert {panels.panel_of(n) for n in ("h22-tool", "h22-kit", "h22-raw")} == {panels.USE_PANEL}
    placed = panels.assign(app, register_commands(app, path=path, load=load))
    in_dev = {n for n, p in placed.items() if p == panels.DEV_PANEL}
    assert in_dev == {"h22-tool", "h22-kit", "h22-raw", "task"}  # `task` is in the built-in dev list
    assert placed["h22-run"] == placed["doctor"] == panels.USE_PANEL
    shown = CliRunner().invoke(app, ["--help"]).output
    use, dev = shown.index(panels.USE_PANEL), shown.index(panels.DEV_PANEL)
    assert use < shown.index(" h22-run ") < dev
    assert all(shown.index(f" {n} ") > dev for n in ("h22-tool", "h22-kit", "H22_Raw"))


@pytest.mark.parametrize("line", ["", "PANEL = 'other'\n", "PANEL = None\n", "PANEL = ['dev']\n"])
def test_a_module_without_a_valid_panel_is_refused_before_it_registers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, line: str
) -> None:
    source = _command("h22-tool").replace("PANEL = 'use'\n", line)
    path, load = _fake_package(tmp_path, monkeypatch, nopanel=source)
    app = _app()
    with pytest.raises(CommandModuleError, match="cli/commands/nopanel must declare PANEL"):
        register_commands(app, path=path, load=load)
    assert [c.name for c in app.registered_commands] == ["doctor", None]


def test_a_group_without_a_name_of_its_own_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = (
        "import typer\n"
        "PANEL = 'dev'\n"
        "def register(app: typer.Typer) -> None:\n"
        "    sub = typer.Typer()\n"
        "    sub.command('h22-merged')(lambda: None)\n"
        "    app.add_typer(sub)\n"
    )
    path, load = _fake_package(tmp_path, monkeypatch, anon=source)
    with pytest.raises(CommandModuleError, match="adds a group without a name"):
        register_commands(_app(), path=path, load=load)


@pytest.mark.parametrize(("name", "panel"), [("verify", "use"), ("quick", "dev"), ("console-e2e", "use")])
def test_a_declared_panel_cannot_move_a_listed_command(name: str, panel: str) -> None:
    with pytest.raises(ValueError, match=f"another panel: {name}"):
        panels.assign(_app(), {name: panels.DECLARABLE[panel]})
    assert panels.assign(_app(), {name: panels.panel_of(name)})["doctor"] == panels.USE_PANEL


# ----- names are compared as the panels read them


def _into_task(subcommand: str) -> str:
    """A module that adds a command to the group `task` of the app."""
    return (
        "import typer\n"
        "PANEL = 'use'\n"
        "def register(app: typer.Typer) -> None:\n"
        f"    app.registered_groups[0].typer_instance.command({subcommand!r})(lambda: None)\n"
    )


@pytest.mark.parametrize(
    ("source", "clash"),
    [
        (_command("Doctor", panel="dev"), "factory Doctor"),
        (_command("DRY_RUN", panel="dev"), "factory DRY_RUN"),  # `dry-run` in the app
        (_command("dry_run"), "factory dry_run"),
        (_command("Task", panel="dev"), "factory Task"),
        (_group("TASK", "x", panel="dev"), "factory TASK"),
        (_group("Doctor", "x"), "factory Doctor"),
        (_into_task("Done"), "factory task Done"),
    ],
)
def test_a_variant_spelling_of_a_taken_name_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str, clash: str
) -> None:
    path, load = _fake_package(tmp_path, monkeypatch, variant=source)
    with pytest.raises(CommandModuleError) as refused:
        register_commands(_app(), path=path, load=load)
    assert f"`{clash}`" in str(refused.value)


# ----- only source files of the package are command modules


def _refused_origin(path: list[str], load: Callable[[str], ModuleType], name: str) -> None:
    importlib.invalidate_caches()
    loaded: list[str] = []

    def recording(module: str) -> ModuleType:
        loaded.append(module)
        return load(module)

    with pytest.raises(CommandModuleError, match=rf"cli/commands/{name} is not a \.py file"):
        register_commands(_app(), path=path, load=recording)
    assert name not in loaded, "refused before any of its code runs"


def test_a_sourceless_pyc_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path, load = _fake_package(tmp_path, monkeypatch)
    source = tmp_path / "ghost_source.py"
    source.write_text(_command("ghost"))
    py_compile.compile(str(source), cfile=str(Path(path[0]) / "ghost.pyc"), doraise=True)
    _refused_origin(path, load, "ghost")


@pytest.mark.parametrize("beside_source", [False, True])
def test_an_extension_module_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, beside_source: bool
) -> None:
    # beside `ghost.py` the extension is what Python would import
    path, load = _fake_package(tmp_path, monkeypatch)
    (Path(path[0]) / "ghost.so").write_bytes(b"not a library")
    if beside_source:
        (Path(path[0]) / "ghost.py").write_text(_command("ghost"))
    _refused_origin(path, load, "ghost")


def test_a_sourceless_package_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path, load = _fake_package(tmp_path, monkeypatch)
    (Path(path[0]) / "ghost").mkdir()
    source = tmp_path / "ghost_source.py"
    source.write_text(_command("ghost"))
    py_compile.compile(str(source), cfile=str(Path(path[0]) / "ghost/__init__.pyc"), doraise=True)
    _refused_origin(path, load, "ghost")


@pytest.mark.parametrize("name", ["linked.py", "linked"])
def test_a_link_out_of_the_package_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    path, load = _fake_package(tmp_path, monkeypatch)
    outside = tmp_path / "outside"
    (outside / "linked").mkdir(parents=True)
    (outside / "linked.py").write_text(_command("linked"))
    (outside / "linked/__init__.py").write_text(_command("linked"))
    (Path(path[0]) / name).symlink_to(outside / name)
    _refused_origin(path, load, "linked")


def test_a_package_with_source_inside_is_a_command_module(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, load = _fake_package(tmp_path, monkeypatch)
    (Path(path[0]) / "kit").mkdir()
    (Path(path[0]) / "kit/__init__.py").write_text(_command("h22-kit"))
    importlib.invalidate_caches()
    assert register_commands(_app(), path=path, load=load) == {"h22-kit": panels.USE_PANEL}


def test_a_directory_added_to_the_package_path_is_outside_the_package(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "h22outside.py").write_text(_command("h22-outside"))
    monkeypatch.setattr(commands, "__path__", [str(COMMANDS_DIR), str(tmp_path)])
    importlib.invalidate_caches()
    with pytest.raises(CommandModuleError, match=r"cli/commands/h22outside is not a \.py file"):
        register_commands(_app())
    assert "mlops_factory.cli.commands.h22outside" not in sys.modules


# ----- register adds commands and changes nothing that exists


def _changing(*lines: str) -> str:
    body = "".join(f"    {line}\n" for line in lines)
    return "import typer\nPANEL = 'use'\ndef register(app: typer.Typer) -> None:\n" + body


@pytest.mark.parametrize(
    "line",
    [
        "app.callback()(lambda: None)",
        "app.callback(help='mine')(lambda: None)",
        "app.info.help = 'mine'",
        "app.info.context_settings = {'help_option_names': ['-x']}",
        "app.pretty_exceptions_enable = False",
        "app.registered_groups[0].typer_instance.callback()(lambda: None)",
        "app.registered_groups[0].typer_instance.info.help = 'mine'",
        "app.registered_groups[0].help = 'mine'",
        "app.registered_commands[0].help = 'mine'",
        "app.registered_commands[0].callback = lambda: None",
        "app.registered_commands.pop(0)",
        "app.registered_groups.clear()",
    ],
)
def test_a_module_that_changes_what_exists_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, line: str
) -> None:
    path, load = _fake_package(tmp_path, monkeypatch, meddler=_changing(line))
    with pytest.raises(CommandModuleError, match="cli/commands/meddler changes"):
        register_commands(_app(), path=path, load=load)


def test_a_change_made_while_the_module_is_imported_is_refused_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # a module can reach a mounted group without `app`, by importing the object, and change it at import time
    source = (
        "import typer\n"
        "from . import _mounted\n"
        "_mounted.sub.callback()(lambda: None)\n"
        "PANEL = 'use'\n"
        "def register(app: typer.Typer) -> None:\n"
        "    pass\n"
    )
    path, load = _fake_package(
        tmp_path, monkeypatch, _mounted="import typer\nsub = typer.Typer()\n", early=source
    )
    app = _app()
    app.add_typer(load("_mounted").sub, name="mounted")
    with pytest.raises(CommandModuleError, match="cli/commands/early changes"):
        register_commands(app, path=path, load=load)


def test_a_new_group_may_have_its_own_callback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = _changing(
        "sub = typer.Typer()",
        "sub.callback()(lambda: None)",
        "sub.command('x')(lambda: None)",
        "app.add_typer(sub, name='h22-own')",
    )
    path, load = _fake_package(tmp_path, monkeypatch, own=source)
    app = _app()
    assert register_commands(app, path=path, load=load) == {"h22-own": panels.USE_PANEL}
    assert CliRunner().invoke(app, ["h22-own", "x"]).exit_code == 0


def _imports_of_main(source: str) -> list[int]:
    lines: list[int] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:  # relative, from mlops_factory.cli.commands
                package = ["mlops_factory", "cli", "commands"][: 4 - node.level]
                base = ".".join([*package, *([base] if base else [])])
            names = [base, *(f"{base}.{a.name}" for a in node.names)]
        else:
            continue
        if any(n == "mlops_factory.cli.main" for n in names):
            lines.append(node.lineno)
    return lines


def test_no_command_module_imports_the_main_module() -> None:
    bad = {p.name: _imports_of_main(p.read_text("utf-8")) for p in sorted(COMMANDS_DIR.rglob("*.py"))}
    assert not {name: lines for name, lines in bad.items() if lines}
    for source in (
        "import mlops_factory.cli.main\n",
        "from mlops_factory.cli.main import app\n",
        "from mlops_factory.cli import main\n",
        "def f():\n    from ..main import _root\n",
        "from .. import main\n",
    ):
        assert _imports_of_main(source), source
    assert not _imports_of_main("from mlops_factory.cli import panels\n")


# ----- the real app (needs `panels.assign(app, register_commands(app))` in cli/main.py)

_DUMP = """
import json, typer
from mlops_factory.cli.main import app

def walk(command, prefix):
    for name, sub in getattr(command, "commands", {}).items():
        options = sorted(o for p in sub.params for o in p.opts)
        panel = getattr(sub, "rich_help_panel", None)  # unset below a group: a typer placeholder object
        yield prefix + name, [sub.help, panel if isinstance(panel, str) else None, options]
        yield from walk(sub, prefix + name + " ")

print(json.dumps(dict(walk(typer.main.get_command(app), ""))))
"""

_RUN = """
import sys
from mlops_factory.cli.main import main
raise SystemExit(main(sys.argv[1:]))
"""


def _source_copy(tmp_path: Path, **modules: str) -> Path:
    """A copy of `src/` with these modules placed in its `cli/commands/`."""
    src = tmp_path / "src"
    shutil.copytree(
        ROOT / "src/mlops_factory", src / "mlops_factory", ignore=shutil.ignore_patterns("__pycache__")
    )
    for name, source in modules.items():
        (src / "mlops_factory/cli/commands" / f"{name}.py").write_text(source)
    return src


def _child(code: str, *argv: str, src: Path | None = None) -> subprocess.CompletedProcess[str]:
    """Run `code` with the installed package, or with the copy at `src`."""
    env = dict(os.environ)
    if src is not None:
        env["PYTHONPATH"] = str(src)
        code = f"import mlops_factory\nassert mlops_factory.__file__.startswith({str(src)!r})\n" + code
    return subprocess.run(
        [sys.executable, "-c", code, *argv], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120
    )


def _tree(src: Path | None = None) -> dict[str, Any]:
    done = _child(_DUMP, src=src)
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout)


@pytest.mark.parametrize("panel", ["use", "dev"])
def test_the_real_app_keeps_its_commands_and_gains_the_module(tmp_path: Path, panel: str) -> None:
    src = _source_copy(tmp_path, h22probe=_command("h22-probe", exit_code=69, panel=panel))
    today = _tree()
    more = _tree(src)
    assert set(more) - set(today) == {"h22-probe"}
    assert {name: more[name] for name in today} == today
    assert more["h22-probe"][1] == panels.DECLARABLE[panel]
    run = _child(_RUN, "h22-probe", src=src)
    assert (run.returncode, run.stdout.strip()) == (69, "ran h22-probe"), run.stderr[-2000:]
    for module in (src / "mlops_factory/cli/commands").glob("*.py"):
        if module.name != "__init__.py":
            module.unlink()
    own = _tree(src)  # main.py's commands alone
    assert {"serve", "verify", "task done", "data split", "quick run"} <= set(own)
    assert {name: today.get(name) for name in own} == own
    assert (own["serve"][1], own["verify"][1]) == (panels.USE_PANEL, panels.DEV_PANEL)


@pytest.mark.parametrize(
    ("source", "refusal"),
    [
        (_command("doctor"), "`factory doctor`"),
        (_group("quick", "x"), "`factory quick`"),
        (_command("Doctor", panel="dev"), "`factory Doctor`"),
        (_command("Serve", panel="dev"), "`factory Serve`"),
        (_group("Data", "x", panel="dev"), "`factory Data`"),
        (_changing("app.callback()(lambda: None)"), "changes"),
    ],
)
def test_the_real_app_refuses_a_module_that_takes_or_changes_a_command(
    tmp_path: Path, source: str, refusal: str
) -> None:
    run = _child(_RUN, "--help", src=_source_copy(tmp_path, h22clash=source))
    assert run.returncode != 0
    assert "CommandModuleError" in run.stderr and refusal in run.stderr, run.stderr[-2000:]
    assert run.stdout == ""
