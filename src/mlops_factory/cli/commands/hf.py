"""`factory hf inspect` (D05, ADR-0087): reads a repo's metadata and prints a registration proposal.

The commands live in `data/hf_cli.py` (`hf_app`); this module only mounts the group (H22), so `cli/main.py` is
not edited for it. `factory fetch --asset hf:<id>` is the `--asset` option of `fetch` in `cli/main.py`.
"""

from __future__ import annotations

from typing import Literal

import typer

PANEL: Literal["use", "dev"] = "use"


def register(app: typer.Typer) -> None:
    from mlops_factory.data.hf_cli import hf_app

    app.add_typer(hf_app, name="hf")
