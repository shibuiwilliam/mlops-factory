"""`factory discover init|profile` (ADR-0088, A08). A module in `cli/commands/` mounts `discover_app`.

- `factory discover init [--kpi-name T] [--kpi-definition T] [--direction increase|decrease] [--decision T]
  [--population T] [--lever T]... [--data T]`: creates `.factory/discovery/<id>/goal.json`. A field that is
  not given is `unknown`; it is never filled in. The words go into `goal.json` only.
- `factory discover profile --id ID --data FILE [--profile lite|standard|extended]`: a profile of the table
  without a target column, aggregates only, into `profile.json` beside the goal.

Output: ONE line of JSON on stdout (sorted keys): the id, the project-relative location, digests, counts, the
exit code and the reason code. stderr carries one short line with a reason code. Neither a goal word nor a
data value, a column name or a data path is ever printed; an unexpected exception is reported by its class
name only. Exit codes: 0 done, 1 refused or failed, 3 outside a project, 64 usage error.

Importing this module stays light: the table libraries are imported inside the commands.
"""

import json
import sys
from collections.abc import Callable
from typing import Annotated, Any, NoReturn

import typer
from typer.core import TyperGroup

from mlops_factory.discovery.errors import EXIT_ROOT, EXIT_USAGE, DiscoveryError, Reason, class_name


class _JsonUsageGroup(TyperGroup):
    """A usage error (an unknown option or command, an option without its value) is the contract's JSON line
    and exit 64, like every other refusal; click's own text echoes what was typed."""

    def make_context(self, info_name: str | None, args: list[str], parent: Any = None, **extra: Any) -> Any:
        try:
            return super().make_context(info_name, args, parent=parent, **extra)
        except Exception as err:  # noqa: BLE001 - only a usage error is handled, any other is re-raised
            self._usage_stop(err)

    def invoke(self, ctx: Any) -> Any:
        try:
            return super().invoke(ctx)
        except Exception as err:  # noqa: BLE001 - only a usage error is handled, any other is re-raised
            self._usage_stop(err)

    @staticmethod
    def _usage_stop(err: Exception) -> NoReturn:
        # Typer 0.29 carries its own copy of click, so the class is recognised by its name in the MRO
        names = {c.__name__ for c in type(err).__mro__}
        if "UsageError" not in names or "NoArgsIsHelpError" in names:
            raise err
        _stop(Reason.invalid_argument.value, EXIT_USAGE, {"detail": {"why": "usage"}})
        raise typer.Exit(EXIT_USAGE)


discover_app = typer.Typer(
    cls=_JsonUsageGroup,
    no_args_is_help=True,
    help="Goal-driven discovery: organise the goal and look at a table without a target (dev only)",
)

OUTSIDE_PROJECT = "outside_project"


def _print(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n")
    sys.stdout.flush()


def _stop(reason: str, code: int, extra: dict[str, Any] | None = None) -> int:
    _print({"exit_code": code, "reason": reason, **(extra or {})})
    sys.stderr.write(f"discover: {reason}\n")
    return code


def _handled(body: Callable[[], int]) -> NoReturn:
    """Run a command body that prints its payload and returns the exit code; any error becomes the contract's
    JSON line and exit code (a `DiscoveryError` by its reason, any other exception by its class name)."""
    try:
        code = body()
    except typer.Exit:
        raise
    except DiscoveryError as err:
        code = _stop(err.reason, err.exit_code, {"detail": err.detail} if err.detail else None)
    except Exception as exc:  # noqa: BLE001 - never print a library's message: it can quote a value
        code = _stop(Reason.internal_error.value, 1, {"exception": class_name(exc)})
    raise typer.Exit(code)


def _fpaths() -> Any:
    """The factory paths of the project that holds the working directory, or exit 3 (outside a project)."""
    from mlops_factory.paths import FactoryPaths, ProjectRootError, find_project_root

    try:
        return FactoryPaths(find_project_root())
    except ProjectRootError:
        _stop(OUTSIDE_PROJECT, EXIT_ROOT)
        raise typer.Exit(EXIT_ROOT) from None


def _do_init(given: dict[str, Any]) -> int:
    from mlops_factory.discovery import store
    from mlops_factory.discovery.ids import DiscoveryPaths

    paths = _fpaths()
    doc = store.init_goal(paths, given)
    where = DiscoveryPaths(paths, doc.discovery_id)
    _print(
        {
            "discovery_id": doc.discovery_id,
            "goal": where.relative(where.goal_path),
            "goal_digest": doc.digest,
            "confirmed": doc.fields.confirmed_names(),
            "unknown": doc.fields.unknown_names(),
            "exit_code": 0,
            "reason": None,
        }
    )
    return 0


@discover_app.command("init")
def init(
    kpi_name: Annotated[
        str | None, typer.Option("--kpi-name", help="the KPI's name, in the user's words")
    ] = None,
    kpi_definition: Annotated[
        str | None, typer.Option("--kpi-definition", help="how the KPI is measured, in the user's words")
    ] = None,
    direction: Annotated[
        str | None, typer.Option("--direction", help="increase | decrease (the better direction of the KPI)")
    ] = None,
    decision: Annotated[
        str | None, typer.Option("--decision", help="the decision the KPI influences, in the user's words")
    ] = None,
    population: Annotated[
        str | None, typer.Option("--population", help="whom or what the decision is about")
    ] = None,
    lever: Annotated[
        list[str] | None, typer.Option("--lever", help="an action that can change the KPI (repeatable)")
    ] = None,
    data: Annotated[
        str | None, typer.Option("--data", help="what data exists, in words (not a file path)")
    ] = None,
) -> None:
    """Record the goal: each field the user gave is confirmed, every other field stays unknown."""
    given: dict[str, Any] = {
        "kpi_name": kpi_name,
        "kpi_definition": kpi_definition,
        "direction": direction,
        "decision": decision,
        "population": population,
        "levers": lever if lever else None,
        "data": data,
    }
    _handled(lambda: _do_init(given))


def _do_profile(discovery_id: str, data: str, profile: str) -> int:
    from mlops_factory.discovery import profile as profile_mod
    from mlops_factory.discovery import store
    from mlops_factory.discovery.ids import DiscoveryPaths

    paths = _fpaths()
    doc = store.run_profile(paths, discovery_id, data, profile=profile)
    where = DiscoveryPaths(paths, discovery_id)
    _print(
        {
            "discovery_id": discovery_id,
            "profile": where.relative(where.profile_path),
            "profile_digest": doc["digest"],
            "goal_digest": doc["goal_digest"],
            "n_rows": doc["n_rows"],
            "n_columns": doc["n_columns"],
            "warning_counts": profile_mod.warning_counts(doc["warnings"]),
            "exit_code": 0,
            "reason": None,
        }
    )
    return 0


@discover_app.command("profile")
def profile(
    discovery_id: Annotated[str | None, typer.Option("--id", help="a discovery id: YYYYMMDD-uuid")] = None,
    data: Annotated[
        str | None, typer.Option("--data", help="CSV, TSV or Parquet file (not under .factory)")
    ] = None,
    profile_name: Annotated[
        str, typer.Option("--profile", help="lite | standard | extended (the size limits)")
    ] = "lite",
) -> None:
    """Profile a table without a target column: types, missing, cardinality, role candidates, cautions."""

    def body() -> int:
        missing = [n for n, v in (("id", discovery_id), ("data", data)) if v is None]
        if missing:
            raise DiscoveryError(Reason.invalid_argument, why="required", fields=missing)
        assert discovery_id is not None and data is not None
        return _do_profile(discovery_id, data, profile_name)

    _handled(body)
