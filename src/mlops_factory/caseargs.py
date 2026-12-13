"""One way to take a `--case` argument: the ids in use, an old name refused with a hint (V17, ADR-0086).

Every command line that takes a case id uses this module, so that none of them accepts `anomaly` (the old
name) as new input or answers it with a bare "invalid choice". The refusal names the id to use
(`'anomaly' is the old name of this case; use 'anomaly_demo'`) and exits with the usage code 64.

* `case_callback(allow_all=...)`: a Typer option callback (`typer.Option("--case", callback=...)`);
* `case_type(allow_all=...)`: an argparse `type=` function (an `argparse.ArgumentTypeError` for a refusal,
  which argparse reports with its own usage exit 2: the message is the hint);
* `parse_case`: the check itself (returns the id in use or raises `CaseIdError`).

This module imports only `caseids` (and Typer lazily), so the runtime processes may import it.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable

from mlops_factory.caseids import CaseIdError, all_known_names, parse_input

__all__ = ["ALL", "EXIT_USAGE", "case_callback", "case_type", "parse_case"]

EXIT_USAGE = 64
ALL = "all"


def parse_case(value: object, *, allow_all: bool = False, lenient: bool = False) -> str:
    """The case id in use for `value`; `all` when it is allowed and given. An old name raises `CaseIdError`
    whose message names the new id. `lenient`: a name that is none of the twelve built-in names is returned as
    it is (a command that also takes the case of a test or a plugin); only an old name is refused."""
    if allow_all and value == ALL:
        return ALL
    if lenient and not (isinstance(value, str) and value in all_known_names()):
        return str(value)  # (a case of a test or a plugin)
    return parse_input(value)


def case_callback(*, allow_all: bool = False, lenient: bool = False) -> Callable[[str | None], str | None]:
    """A Typer callback for a `--case` option: the id in use, or a message on stderr and exit 64."""
    import typer

    def callback(value: str | None) -> str | None:
        if value is None:  # an optional option that was not given
            return None
        try:
            return parse_case(value, allow_all=allow_all, lenient=lenient)
        except CaseIdError as exc:
            typer.echo(str(exc), err=True)
            raise typer.Exit(EXIT_USAGE) from exc

    return callback


def case_type(*, allow_all: bool = False, lenient: bool = False) -> Callable[[str], str]:
    """An argparse `type=` function for a `--case` argument."""

    def convert(value: str) -> str:
        try:
            return parse_case(value, allow_all=allow_all, lenient=lenient)
        except CaseIdError as exc:
            raise argparse.ArgumentTypeError(str(exc)) from exc

    convert.__name__ = "case"
    return convert
