"""`factory discover init|profile` (ADR-0088, A08): the commands live in `discovery/cli.py`; this module only
mounts the group (H22), so `cli/main.py` is not edited."""

from __future__ import annotations

from typing import Literal

import typer

PANEL: Literal["use", "dev"] = "use"


def register(app: typer.Typer) -> None:
    from mlops_factory.discovery.cli import discover_app

    app.add_typer(discover_app, name="discover")
