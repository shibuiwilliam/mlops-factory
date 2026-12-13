"""`factory drift ...` commands (O02). `cli/main.py` mounts them: `app.add_typer(drift_app, name="drift")`.

- `factory drift init --case C --reference PATH [--outputs PATH] [--split train]`: stores the case's
  default monitoring config (version 1, thresholds unknown) if none is stored, and a baseline built from
  a train/dev Parquet (`--outputs`: the predictor's output fields on the same rows, in the same order).
  The files must pass `guard.check_reference_file` (no operator area, no acceptance-named component,
  no hard link to operator files) and every row must be in that split per the case's split assignment.
- `factory drift check --case C [--release R] [--since T] [--until T] [--baseline D] [--config-version N]`:
  checks the exported PredictionEvents of one release against the baseline with the latest (or given)
  config, stores the DriftReport, records the alert decisions and prints a JSON summary. A config with
  synthetic replay values (`config.ReplayMarker`, L02) is refused here: `load_config` refuses it in the
  live directory, and `check_provenance` refuses it for the (never simulated) exported records.

Exit codes: 0 when the report was written (whatever its verdicts: drift is a finding, not an error),
1 when the check could not run, 3 outside the project boundary.
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import typer

from mlops_factory.cli.case_args import case_callback
from mlops_factory.paths import FactoryPaths, ProjectRootError, find_project_root

EXIT_FAIL, EXIT_BOUNDARY = 1, 3

drift_app = typer.Typer(no_args_is_help=True, help="drift checks and reports (O02)")


def _paths() -> FactoryPaths:
    try:
        return FactoryPaths(find_project_root())
    except ProjectRootError as exc:
        print(f"drift: project boundary error: {exc}", file=sys.stderr)
        raise typer.Exit(EXIT_BOUNDARY) from exc


def _when(value: str | None) -> datetime | None:
    if value is None:
        return None
    t = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if t.tzinfo is None:
        raise typer.BadParameter("timestamps need a timezone (e.g. 2026-11-15T00:00:00Z)")
    return t.astimezone(UTC)


@drift_app.command("init")
def init(
    case: Annotated[str, typer.Option(help="case id (<case>_demo)", callback=case_callback())],
    reference: Annotated[Path, typer.Option(help="train/dev Parquet with the contract's input columns")],
    split: Annotated[str, typer.Option(help="train | dev | train+dev | replay")] = "train",
    outputs: Annotated[
        Path | None, typer.Option(help="Parquet of output fields aligned with --reference")
    ] = None,
) -> None:
    """Store the default config (if none) and a baseline from train/dev data."""
    import pandas as pd

    from mlops_factory.monitoring.drift.baseline import BaselineError, build_baseline, store_baseline
    from mlops_factory.monitoring.drift.config import ConfigError, default_config, load_config, store_config
    from mlops_factory.monitoring.drift.guard import AcceptanceRefused, check_reference_file

    paths = _paths()
    try:
        ref_path = check_reference_file(reference, paths=paths)  # location, symlinks, hard links
        out_path = check_reference_file(outputs, paths=paths) if outputs is not None else None
        try:
            config = load_config(paths, case)
        except ConfigError:
            config = default_config(case)
            store_config(paths, config)
        frame = pd.read_parquet(ref_path)
        out = pd.read_parquet(out_path) if out_path is not None else None
        # build_baseline also checks every row against the case's split assignment
        baseline = build_baseline(
            config, frame, split=split, outputs=out, created_at=datetime.now(UTC), paths=paths
        )
        digest, path = store_baseline(paths, baseline)
    except (AcceptanceRefused, BaselineError, ConfigError, OSError, ValueError) as exc:
        print(f"drift init: {type(exc).__name__}: {exc}"[:600], file=sys.stderr)
        raise typer.Exit(EXIT_FAIL) from exc
    print(
        json.dumps({"baseline": digest, "path": str(path.relative_to(paths.root)), "config": config.version})
    )


@drift_app.command("check")
def check_cmd(
    case: Annotated[str, typer.Option(help="case id (<case>_demo)", callback=case_callback())],
    release: Annotated[str | None, typer.Option(help="release id (required if events span releases)")] = None,
    since: Annotated[str | None, typer.Option(help="window start, inclusive (ISO 8601 with zone)")] = None,
    until: Annotated[str | None, typer.Option(help="window end, exclusive (ISO 8601 with zone)")] = None,
    baseline: Annotated[
        str | None, typer.Option(help="baseline digest (default: the only one stored)")
    ] = None,
    config_version: Annotated[
        int | None, typer.Option(help="monitoring config version (default: latest)")
    ] = None,
) -> None:
    """Check one release's online records and store the DriftReport."""
    from mlops_factory.monitoring.drift.alerts import AlertLedger
    from mlops_factory.monitoring.drift.baseline import BaselineError, load_baseline
    from mlops_factory.monitoring.drift.config import ConfigError, check_provenance, load_config
    from mlops_factory.monitoring.drift.report import store_report
    from mlops_factory.monitoring.drift.signals import check
    from mlops_factory.monitoring.drift.windows import WindowError, window_from_exported_events

    paths = _paths()
    try:
        config = load_config(paths, case, config_version)
        base = load_baseline(paths, case, baseline)
        window = window_from_exported_events(
            paths, config, release_id=release, start=_when(since), end=_when(until)
        )
        check_provenance(config, window_simulated=window.simulated)  # live records: never replay values
        report = check(window, base, config, created_at=window.end or datetime.now(UTC))
        digest, path = store_report(paths, report)
        with AlertLedger.for_paths(paths) as ledger:
            decisions = ledger.record(report, digest, config, now=datetime.now(UTC))
    except (BaselineError, ConfigError, WindowError, OSError, ValueError) as exc:
        print(f"drift check: {type(exc).__name__}: {exc}"[:600], file=sys.stderr)
        raise typer.Exit(EXIT_FAIL) from exc
    summary = {
        "report": digest,
        "path": str(path.relative_to(paths.root)),
        "verdict": report.verdict,
        "quality": report.quality,
        "signals": {s.kind: s.verdict for s in report.signals},
        "diagnoses": list(report.diagnoses),
        "alerts": {d.signal: d.action for d in decisions},
        "effect": report.effect,
    }
    print(json.dumps(summary, sort_keys=True))
