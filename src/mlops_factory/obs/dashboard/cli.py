"""`factory dashboard ...` commands (O01). `cli/main.py` mounts them:
`app.add_typer(dashboard_app, name="dashboard")`.
Also runnable as `python -m mlops_factory.obs.dashboard.cli`.

- `factory dashboard build [--out DIR] [--trace PREDICTION_ID ...] [--as-of TIME] [--min-coverage X
  --min-labels N]`: reads a consistent read-only snapshot of the control ledger, the prediction
  exports and the stored documents, and writes `dashboard.html` (static, no external resource),
  `dashboard.json` and `metrics.csv` to DIR (default `.factory/reports/dashboard/`). `--min-coverage`
  is the caller's coverage policy for cases without a recorded human decision; it is shown as the
  caller's value, never as a decision. `--profile` bounds the ledger copied into memory (a larger
  ledger is not read: every value that needs it is `unavailable` until a larger profile is used; nothing
  is pruned). Default: the profile `make setup` recorded (`.factory/runtime/profile.json`), else `lite`,
  said so in the output (`profile_source`).
- `factory dashboard trace PREDICTION_ID [--as-of TIME]`: the correlation of one prediction (release,
  candidate, run, data, feedback state, review, A/B assignment, incidents, export) as JSON.

Nothing is written to the ledger, the exports or the documents. Output (stdout) is one JSON object of
paths, counts and ids. Exit codes: 0 done, 1 the dashboard could not be built (or the traced id was not
found), 3 outside the project boundary, 64 a refused argument (an `--as-of` that is not a time or is in
the future, an invalid coverage policy or profile).
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

import typer

EXIT_FAIL, EXIT_BOUNDARY, EXIT_USAGE = 1, 3, 64

dashboard_app = typer.Typer(
    no_args_is_help=True, help="Read-only observability dashboard and export of the factory (O01)"
)

ProfileOpt = Annotated[
    str | None,
    typer.Option(
        "--profile",
        help="resource profile (lite/standard/extended) bounding the ledger copied into memory;"
        " default: the profile `make setup` recorded, else lite",
    ),
]
AsOfOpt = Annotated[
    str | None, typer.Option("--as-of", help="RFC 3339 time (default: the snapshot time); not in the future")
]


def _root() -> Path:
    from mlops_factory.paths import ProjectRootError, find_project_root

    try:
        return find_project_root()
    except ProjectRootError as exc:
        print(f"dashboard: project boundary error: {exc}", file=sys.stderr)
        raise typer.Exit(EXIT_BOUNDARY) from exc


def _as_of(text: str | None) -> datetime | None:
    if text is None:
        return None
    try:
        value = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as exc:
        print("dashboard: --as-of is not an RFC 3339 time", file=sys.stderr)
        raise typer.Exit(EXIT_USAGE) from exc
    if value.tzinfo is None:
        print("dashboard: --as-of needs a timezone", file=sys.stderr)
        raise typer.Exit(EXIT_USAGE)
    return value.astimezone(UTC)


def _profile(name: str | None) -> str | None:
    from mlops_factory.profiles import PROFILES

    if name is not None and name not in PROFILES:
        print(f"dashboard: --profile must be one of {sorted(PROFILES)}", file=sys.stderr)
        raise typer.Exit(EXIT_USAGE)
    return name


def _print(data: Any) -> None:
    print(json.dumps(data, sort_keys=True, ensure_ascii=False))


@dashboard_app.command("build")
def build_cmd(
    out: Annotated[Path | None, typer.Option("--out", help="output directory")] = None,
    trace: Annotated[
        list[str] | None, typer.Option("--trace", help="prediction id to correlate (repeatable)")
    ] = None,
    as_of: AsOfOpt = None,
    min_coverage: Annotated[
        float | None, typer.Option("--min-coverage", help="caller's coverage policy (not a decision)")
    ] = None,
    min_labels: Annotated[int, typer.Option("--min-labels", min=1)] = 1,
    profile: ProfileOpt = None,
) -> None:
    """Build the HTML dashboard and the JSON/CSV export."""
    from mlops_factory.paths import FactoryPaths

    from .collect import AsOfInFuture, build
    from .export import write_all

    paths = FactoryPaths(_root())
    when = _as_of(as_of)
    profile = _profile(profile)
    policy = None
    if min_coverage is not None:
        from mlops_factory.feedback.rules import CoveragePolicy

        try:
            policy = CoveragePolicy(min_coverage, min_labels)
        except ValueError as exc:
            print(f"dashboard: {exc}", file=sys.stderr)
            raise typer.Exit(EXIT_USAGE) from exc
    try:
        d = build(paths, as_of=when, policy=policy, traces=trace or (), profile=profile)
    except AsOfInFuture as exc:  # the only refused argument found while building
        print(f"dashboard build: {exc}"[:400], file=sys.stderr)
        raise typer.Exit(EXIT_USAGE) from exc
    except Exception as exc:  # reported with its type, never a traceback with data
        print(f"dashboard build: {type(exc).__name__}"[:400], file=sys.stderr)
        raise typer.Exit(EXIT_FAIL) from exc
    target = out or (paths.reports / "dashboard")
    files = write_all(d, target)
    states: dict[str, int] = {}
    for r in d.rows:
        for v in r.values:
            states[v.state] = states.get(v.state, 0) + 1
    _print(
        {
            "files": {k: str(p) for k, p in files.items()},
            "values": sum(states.values()),
            "states": states,
            "sources": len(d.sources),
            "traces": len(d.traces),
            "problems": len(d.problems),
            "snapshot_read_ms": d.snapshot.get("read_ms"),
            "profile": d.snapshot.get("profile"),
            "profile_source": d.snapshot.get("profile_source"),
            "snapshot_problem": d.snapshot.get("problem"),
        }
    )


@dashboard_app.command("trace")
def trace_cmd(
    prediction_id: Annotated[str, typer.Argument(help="online prediction id (pa-<32 hex>.<index>)")],
    as_of: AsOfOpt = None,
    profile: ProfileOpt = None,
) -> None:
    """Correlate one prediction to its release, candidate, run, data, feedback, review and A/B records."""
    from mlops_factory.paths import FactoryPaths

    from .collect import AsOfInFuture, open_context, safe_trace, used_sources

    paths = FactoryPaths(_root())
    when = _as_of(as_of)
    profile = _profile(profile)
    try:
        ctx = open_context(paths, as_of=when, profile=profile)
    except AsOfInFuture as exc:
        print(f"dashboard trace: {exc}"[:400], file=sys.stderr)
        raise typer.Exit(EXIT_USAGE) from exc
    except Exception as exc:  # reported with its type only
        print(f"dashboard trace: {type(exc).__name__}"[:400], file=sys.stderr)
        raise typer.Exit(EXIT_FAIL) from exc
    try:
        t = safe_trace(ctx, prediction_id)
        t["sources"] = [s.as_dict() for s in used_sources(ctx.book, [], [t])]
    finally:
        ctx.duck.close()
        ctx.snap.close()
    _print(t)
    if not t.get("found"):
        raise typer.Exit(EXIT_FAIL)


def main() -> None:
    dashboard_app(prog_name="python -m mlops_factory.obs.dashboard.cli")


if __name__ == "__main__":
    main()
