"""`factory evaluation refreeze` (V14, ADR-0086): a person's re-pin of a renamed case's holdout.

The command itself lives in `approval/cli.py` (`evaluation_app`) with the other human operations; this module
only mounts the group (H22), so `cli/main.py` is not edited.
"""

from __future__ import annotations

from typing import Literal

import typer

PANEL: Literal["use", "dev"] = "use"


def register(app: typer.Typer) -> None:
    from mlops_factory.approval.cli import evaluation_app

    app.add_typer(evaluation_app, name="evaluation")
