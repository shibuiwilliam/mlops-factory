"""`factory hf inspect` and the `hf:<id>` branch of `factory fetch --asset` (D05, ADR-0087).

`cli/commands/hf.py` mounts `hf_app` (H22); `cli/main.py`'s `fetch --asset hf:<id>` calls `fetch_command`.
`inspect` only reads repo metadata and prints a registration proposal (YAML) that a person completes and
adds to `contracts/hf/allow-list.yaml`; nothing here writes that file. The transport is injectable through
`client_factory` (tests set it; None is the anonymous default client).
"""

from __future__ import annotations

from typing import Annotated

import typer
import yaml

from mlops_factory.data.fetch import FetchError
from mlops_factory.data.hf import ClientFactory, fetch_hf_asset, inspect_repo
from mlops_factory.data.hf_allowlist import ALLOW_LIST_PATH, HfRefused, load_allow_list
from mlops_factory.paths import ProjectRootError, find_project_root

EXIT_FAIL, EXIT_BOUNDARY, EXIT_USAGE = 1, 3, 64

hf_app = typer.Typer(no_args_is_help=True, help="Hugging Face import: inspect a repo (D05, ADR-0087)")

# set by tests only: a callable returning an httpx.Client with a fake transport
client_factory: ClientFactory | None = None


@hf_app.command("inspect")
def inspect_command(
    repo: Annotated[str, typer.Argument(help="owner/name")],
    revision: Annotated[
        str, typer.Option("--revision", help="a full 40-hex commit SHA (not a branch or tag)")
    ],
    kind: Annotated[str, typer.Option("--kind", help="dataset or model")] = "dataset",
) -> None:
    """Read the metadata of REPO at a commit and print a registration proposal. Registers nothing.

    No row and no card text is printed; a person completes the proposal and edits the allow-list."""
    try:
        root = find_project_root()
    except ProjectRootError as exc:
        typer.echo(f"project boundary error: {exc}", err=True)
        raise typer.Exit(EXIT_BOUNDARY) from exc
    try:
        allowed = load_allow_list(root / ALLOW_LIST_PATH).allowed_licenses
        proposal = inspect_repo(
            repo, revision, kind=kind, allowed_licenses=allowed, client_factory=client_factory
        )
    except HfRefused as exc:
        typer.echo(f"refused ({exc.code}): {exc}", err=True)
        raise typer.Exit(EXIT_USAGE if exc.code in ("usage", "revision") else EXIT_FAIL) from exc
    except FetchError as exc:
        typer.echo(f"FAILED: {exc}", err=True)
        raise typer.Exit(EXIT_FAIL) from exc
    typer.echo(yaml.safe_dump(proposal, sort_keys=False, allow_unicode=False))


def fetch_command(asset: str, *, offline: bool = False) -> int:
    """`factory fetch --asset hf:<id>`: returns the exit code. Used by cli/main.py."""
    try:
        root = find_project_root()
    except ProjectRootError as exc:
        typer.echo(f"project boundary error: {exc}", err=True)
        return EXIT_BOUNDARY
    try:
        _man, how = fetch_hf_asset(root, asset, offline=offline, client_factory=client_factory)
    except HfRefused as exc:
        typer.echo(f"{asset:<32} REFUSED ({exc.code}): {exc}", err=True)
        return EXIT_FAIL
    except FetchError as exc:
        typer.echo(f"{asset:<32} FAILED: {exc}", err=True)
        return EXIT_FAIL
    typer.echo(f"{asset:<32} {how}")
    return 0
