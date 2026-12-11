"""`factory` commands that live in their own module (H22, ADR-0089 decision 5).

A new command or command group is one new module here, with no edit of `cli/main.py` or `cli/panels.py`:

    PANEL: Literal["use", "dev"] = "use"  # required: the panel of `factory --help` (K04, ADR-0066)

    def register(app: typer.Typer) -> None:
        app.command("name")(function)  # or: app.add_typer(group_app, name="name")

`cli.discovery` imports the modules of this package in sorted order and calls `register`. A name that starts
with `_` is a helper, not a command module. Startup fails if a command or group name is used twice (`Task` and
`task`, `a_b` and `a-b` are one name), or if a module is anything but a `.py` file in this directory (a
leftover `.pyc` of a removed module must be deleted).

Rules for a command module:

- it never imports `mlops_factory.cli.main` (main imports the module: a cycle);
- it keeps imports at module level light, because every `factory` invocation imports it;
- a group is added with a name (`add_typer(group_app, name=...)`);
- `register` only adds: no `app.callback()`, and no change of a setting or a command that exists.
"""
