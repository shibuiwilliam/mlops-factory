"""`factory abtest ...` commands (S06). `cli/main.py` mounts them: `app.add_typer(abtest_app, name="abtest")`.

- `factory abtest template --case C --experiment-id E --salt S --starts-at T --ends-at T`: prints the case's
  online plan with every human value (baseline, MDE, guardrail limits) pending; it cannot start as is.
- `factory abtest sample-size --baseline B --mde D [--kind conversion|mean] [--direction increase|decrease]
  [--treatment-share W]`: the required total and per-arm subjects at alpha 0.05 and power 0.8.
- `factory abtest register PLAN.json|yaml`: validates the plan (the required sample is recomputed) and
  stores it under its digest; prints the digest.
- `factory abtest start DIGEST`, `factory abtest stop DIGEST --reason R`: now (the system clock).
- `factory abtest analyse DIGEST`: prints the report as of now (counts, checks, verdict and reasons; never
  a subject id, record or label). Every look is recorded; there is no other analysis time and no
  unrecorded look. Before the end of the run the report is inconclusive without an estimate.
- `factory abtest replay-aa [--replays N] [--seed S]`: simulated A/A replays of a synthetic recommendation
  plan; prints the share of false winners and of SRM alarms (labelled simulated).

- `factory abtest online-start --case C --plan DIGEST --permit P --shadow-input PARQUET [--router-url URL]
  [--blue-port 8101] [--green-port 8102]` (S09): starts the online experiment of a registered plan next
  to the case's current release (`ReleaseController.start_experiment`: the treatment's worker in the
  free slot, the deploy's shadow check on the shadow input - a Parquet table of the case's input
  columns, never printed or stored -, the permit for the treatment checked, the router's experiment
  document published). 64 when refused before
  anything started, 73 when another release operation is active, 1 when the start was aborted.
- `factory abtest online-stop --case C --reason R [--emergency]` (S09): stops it (the run is `stopped`,
  so its analysis is inconclusive; the treatment's worker is drained and stopped; the route is not
  touched). `--emergency` records the pre-authorised emergency stop.
- `factory abtest online-status --case C` (S09): the open binding and the router's document.

Exit codes: 0 done, 1 refused or failed, 3 outside the project boundary (and 64/73 for `online-start`).
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

import typer

from mlops_factory.cli.case_args import case_callback
from mlops_factory.paths import FactoryPaths, ProjectRootError, find_project_root

EXIT_FAIL, EXIT_BOUNDARY = 1, 3

abtest_app = typer.Typer(no_args_is_help=True, help="A/B plans, records and fixed-horizon analysis (S06)")


def _paths() -> FactoryPaths:
    try:
        return FactoryPaths(find_project_root())
    except ProjectRootError as exc:
        print(f"abtest: project boundary error: {exc}", file=sys.stderr)
        raise typer.Exit(EXIT_BOUNDARY) from exc


def _when(value: str | None) -> datetime | None:
    if value is None:
        return None
    t = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if t.tzinfo is None:
        raise typer.BadParameter("timestamps need a timezone (e.g. 2026-12-01T00:00:00Z)")
    return t.astimezone(UTC)


def _fail(what: str, exc: BaseException) -> typer.Exit:
    print(f"abtest {what}: {type(exc).__name__}: {exc}"[:600], file=sys.stderr)
    return typer.Exit(EXIT_FAIL)


def _emit(data: Any) -> None:
    print(json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False))


@abtest_app.command("template")
def template_cmd(
    case: Annotated[str, typer.Option(help="case id (<case>_demo)", callback=case_callback())],
    experiment_id: Annotated[str, typer.Option(help="experiment identifier")],
    salt: Annotated[str, typer.Option(help="assignment salt (identifier)")],
    starts_at: Annotated[str, typer.Option(help="planned start (ISO 8601 with zone)")],
    ends_at: Annotated[str, typer.Option(help="fixed end (ISO 8601 with zone)")],
) -> None:
    """Print the case's plan template (human values pending)."""
    from pydantic import ValidationError

    from mlops_factory.abtest.plan import PlanError, template_plan

    start, end = _when(starts_at), _when(ends_at)
    assert start is not None and end is not None
    try:
        plan = template_plan(
            case, experiment_id=experiment_id, salt=salt, starts_at=start, ends_at=end, created_at=start
        )
    except (PlanError, ValidationError, ValueError) as exc:
        raise _fail("template", exc) from exc
    _emit({"plan": plan.model_dump(mode="json"), "digest": plan.digest(), "pending": plan.pending()})


@abtest_app.command("sample-size")
def sample_size_cmd(
    baseline: Annotated[
        float, typer.Option(help="planned control rate (conversion) or per-subject SD (mean)")
    ],
    mde: Annotated[float, typer.Option(help="minimum detectable absolute difference")],
    kind: Annotated[str, typer.Option(help="conversion | mean")] = "conversion",
    direction: Annotated[str, typer.Option(help="increase | decrease")] = "increase",
    treatment_share: Annotated[float, typer.Option(help="planned treatment probability")] = 0.5,
) -> None:
    """Required subjects at alpha 0.05 and power 0.8 (pooled score test or Welch z test, two-sided)."""
    from mlops_factory.abtest import stats
    from mlops_factory.abtest.plan import ALPHA, POWER

    if kind not in ("conversion", "mean") or direction not in ("increase", "decrease"):
        raise _fail("sample-size", ValueError("kind is conversion|mean, direction increase|decrease"))
    try:
        size = stats.required_sample(
            kind,  # type: ignore[arg-type]
            baseline,
            mde,
            direction,  # type: ignore[arg-type]
            (1 - treatment_share, treatment_share),
            alpha=ALPHA,
            power=POWER,
        )
    except ValueError as exc:
        raise _fail("sample-size", exc) from exc
    _emit(
        {
            "alpha": ALPHA,
            "power": POWER,
            "required_total": size.total,
            "required_per_arm": {"control": size.per_arm[0], "treatment": size.per_arm[1]},
        }
    )


@abtest_app.command("register")
def register_cmd(plan_file: Annotated[Path, typer.Argument(help="plan document (JSON or YAML)")]) -> None:
    """Validate and store a plan; prints its digest."""
    import yaml
    from pydantic import ValidationError

    from mlops_factory.abtest.plan import ABPlan
    from mlops_factory.abtest.store import ABError, ABStore

    paths = _paths()
    try:
        text = plan_file.read_text(encoding="utf-8")
        data = json.loads(text) if plan_file.suffix == ".json" else yaml.safe_load(text)
        if isinstance(data, dict) and "plan" in data and "schema_version" not in data:
            data = data["plan"]  # the output of `abtest template`
        plan = ABPlan.model_validate(data)
        with ABStore.for_paths(paths) as store:
            digest = store.register_plan(plan)
    except (ABError, ValidationError, OSError, ValueError, yaml.YAMLError) as exc:
        raise _fail("register", exc) from exc
    _emit(
        {
            "digest": digest,
            "experiment_id": plan.experiment_id,
            "version": plan.version,
            "pending": plan.pending(),
        }
    )


@abtest_app.command("start")
def start_cmd(digest: Annotated[str, typer.Argument(help="plan digest")]) -> None:
    """Start the run of a registered plan now (refused while a value is pending)."""
    from mlops_factory.abtest.store import ABError, ABStore

    paths = _paths()
    try:
        with ABStore.for_paths(paths) as store:
            store.start(digest)
    except ABError as exc:
        raise _fail("start", exc) from exc
    _emit({"started": digest})


@abtest_app.command("stop")
def stop_cmd(
    digest: Annotated[str, typer.Argument(help="plan digest")],
    reason: Annotated[str, typer.Option(help="why the run is stopped before its fixed end")],
) -> None:
    """Stop a run now, before its fixed end (its analysis can then only be inconclusive or invalid)."""
    from mlops_factory.abtest.store import ABError, ABStore

    paths = _paths()
    try:
        with ABStore.for_paths(paths) as store:
            store.stop(digest, reason=reason)
    except ABError as exc:
        raise _fail("stop", exc) from exc
    _emit({"stopped": digest})


@abtest_app.command("analyse")
def analyse_cmd(digest: Annotated[str, typer.Argument(help="plan digest")]) -> None:
    """Analyse the records of one plan digest as of now; every look is recorded (no other time, no
    unrecorded look). Before the end of the run the report is inconclusive and has no estimate; after the
    last label cut-off the first report is final and later calls print the same report."""
    from mlops_factory.abtest.store import ABError, ABStore

    paths = _paths()
    try:
        with ABStore.for_paths(paths) as store:
            report = store.analyse(digest)
    except ABError as exc:
        raise _fail("analyse", exc) from exc
    _emit({"report": report.model_dump(mode="json"), "report_digest": report.content_digest()})


@abtest_app.command("replay-aa")
def replay_aa_cmd(
    replays: Annotated[int, typer.Option(help="number of simulated A/A experiments")] = 500,
    seed: Annotated[int, typer.Option(help="random seed")] = 0,
) -> None:
    """Simulated A/A replays of a synthetic recommendation plan (not real users)."""
    from mlops_factory.abtest.plan import SIMULATED_NOTE
    from mlops_factory.abtest.responder import SimulatedResponder, replay_many, simulated_plan

    if replays < 1:
        raise _fail("replay-aa", ValueError("replays must be >= 1"))
    plan = simulated_plan(experiment_id="replay-aa", salt="replay")
    assert plan.required_total is not None
    batch = replay_many(
        plan, SimulatedResponder(base_rate=0.10), n_replays=replays, n_subjects=plan.required_total, seed=seed
    )
    _emit(
        {
            "label": "simulated",
            "note": SIMULATED_NOTE,
            "replays": batch.n_replays,
            "subjects_per_replay": batch.n_subjects,
            "alpha": plan.alpha,
            "false_winner_share": batch.false_winners / batch.n_replays,
            "invalid_share": batch.count("invalid") / batch.n_replays,
            "inconclusive_share": batch.count("inconclusive") / batch.n_replays,
        }
    )


# ----------------------------------------------------------------------------- online (S09)

EXIT_REFUSED, EXIT_BUSY = 64, 73


def _online_controller(case: str, router_url: str | None, blue_port: int, green_port: int) -> Any:
    from mlops_factory.release.controller import ControllerConfig, ReleaseController

    cfg = ControllerConfig(case=case, ports=(blue_port, green_port), router_url=router_url)
    return ReleaseController(_paths(), cfg)


@abtest_app.command("online-start")
def online_start_cmd(
    case: Annotated[str, typer.Option(help="case id (<case>_demo)", callback=case_callback())],
    plan: Annotated[str, typer.Option(help="digest of the registered plan")],
    permit: Annotated[str, typer.Option(help="permit id for the treatment's candidate")],
    shadow_input: Annotated[Path, typer.Option(help="Parquet of input records for the shadow check")],
    router_url: Annotated[
        str, typer.Option(help="the case's router (confirmation)")
    ] = "http://127.0.0.1:8000",
    blue_port: Annotated[int, typer.Option(help="Blue slot port")] = 8101,
    green_port: Annotated[int, typer.Option(help="Green slot port")] = 8102,
) -> None:
    """Start the online A/B experiment of a registered plan (S09)."""
    from mlops_factory.release.cli import _shadow_records
    from mlops_factory.release.controller import ReleaseBusy, ReleaseRefused

    ctl = _online_controller(case, router_url, blue_port, green_port)
    try:
        records = _shadow_records(shadow_input)
    except (OSError, ValueError) as exc:
        raise _fail("online-start", exc) from exc
    try:
        res = ctl.start_experiment(plan, permit, shadow_records=records)
    except ReleaseRefused as exc:
        _emit({"state": "refused", "reasons": list(exc.reasons)})
        raise typer.Exit(EXIT_REFUSED) from exc
    except ReleaseBusy as exc:
        _emit({"state": "busy", "reasons": [str(exc)]})
        raise typer.Exit(EXIT_BUSY) from exc
    _emit(res.as_dict())
    if not res.ok:
        raise typer.Exit(EXIT_FAIL)


@abtest_app.command("online-stop")
def online_stop_cmd(
    case: Annotated[str, typer.Option(help="case id (<case>_demo)", callback=case_callback())],
    reason: Annotated[str, typer.Option(help="why the experiment is stopped")],
    emergency: Annotated[bool, typer.Option(help="the pre-authorised emergency stop")] = False,
    router_url: Annotated[
        str, typer.Option(help="the case's router (confirmation)")
    ] = "http://127.0.0.1:8000",
    blue_port: Annotated[int, typer.Option(help="Blue slot port")] = 8101,
    green_port: Annotated[int, typer.Option(help="Green slot port")] = 8102,
) -> None:
    """Stop the case's online A/B experiment (S09)."""
    ctl = _online_controller(case, router_url, blue_port, green_port)
    _emit(ctl.stop_experiment(reason=reason, emergency=emergency))


@abtest_app.command("online-status")
def online_status_cmd(
    case: Annotated[str, typer.Option(help="case id (<case>_demo)", callback=case_callback())],
) -> None:
    """The case's open online experiment (binding) and the router's experiment document (S09)."""
    from mlops_factory.abtest import online
    from mlops_factory.control.db import connect, migrate

    paths = _paths()
    conn = connect(paths.control_db)
    try:
        migrate(conn)
        b = online.open_binding(conn, case)
        active = online.active_binding(conn, case, online.now_us()) is not None
    finally:
        conn.close()
    try:
        doc = online.read_experiment(paths, case)
    except online.OnlineError as exc:
        raise _fail("online-status", exc) from exc
    _emit(
        {
            "case": case,
            "open": None if b is None else b.public(),
            "running": active,
            "document": None if doc is None else doc.model_dump(mode="json"),
        }
    )
