"""`factory discover init|profile|propose|decide|scaffold|evaluate|report` (ADR-0088, A08, A09, A10). A module
in `cli/commands/` mounts `discover_app`.

- `factory discover init [--kpi-name T] [--kpi-definition T] [--direction increase|decrease] [--decision T]
  [--population T] [--lever T]... [--data T]`: creates `.factory/discovery/<id>/goal.json`. A field that is
  not given is `unknown`; it is never filled in. The words go into `goal.json` only.
- `factory discover profile --id ID --data FILE [--profile lite|standard|extended]`: a profile of the table
  without a target column, aggregates only, into `profile.json` beside the goal.

- `factory discover propose --id ID --file OPTIONS.json`: validates a file of 3 to 5 options
  (one `do_nothing`, one non-ML, every assumption link `unverified`, no assertion that the KPI will
  improve) and writes `options.json` beside the goal and the profile, with their digests.
- `factory discover decide --id ID --option N|opt-N --options-digest D [--actor A]`: A PERSON'S
  operation. The operator token (`FACTORY_OPERATOR_TOKEN` or hidden input, never an argument)
  authenticates a registered human actor; refused inside an agent session. Writes `decision.json`.
  Not offered to agents by the broker.

- `factory discover scaffold --id ID --data FILE --target COL [--template tabular]
  [--task binary|multiclass|regression] [--time-column COL] [--group-column COL] [--exclude COL]...
  [--metric M]`: refuses unless a person's decision for exactly this goal, profile and options stands
  (`gate.require_decision_for`) and the chosen option is an ML option that fits the template (a do-nothing,
  non-ML, collect-data or search option is refused with its own reason). `--data` must be the table that was
  profiled (its SHA-256 is compared); the columns are checked against the table and the profile without being
  printed. Writes `project.json` (template, columns, planned split, baselines, metric, the digests of the
  goal, profile, options and decision, quick settings). Template `tabular` (`--target`) or `ranking`
  (A11: `--user-column`, `--item-column`, `--time-column`,
  optionally `--weight-column`; next-item recommendation from an interaction table, option kind
  `ml_recommendation`; a search idea is `option_not_supported`).
- `factory discover evaluate --id ID [--trials N] [--minutes M] [--seed S]
  [--profile lite|standard|extended]`: runs the quick pipeline (dev evaluation only) for the project and
  records the quick run id in
  `project.json` and in an audit event. One succeeded evaluation per project. It never connects to
  acceptance, a holdout, a permit, serving or the Registry and creates no job row or budget reservation.
- `factory discover report --id ID`: `report.json` and `report.md`: the dev values (the search value marked
  optimistic), the limits, the unverified chain of assumptions up to the KPI, the plan for what must be
  checked online and the decision that stays with a person. It never says that the KPI improves.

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


def _do_propose(discovery_id: str, file: str) -> int:
    from mlops_factory.discovery import project as project_mod
    from mlops_factory.discovery import store
    from mlops_factory.discovery.ids import DiscoveryPaths

    paths = _fpaths()
    doc = store.propose_options(paths, discovery_id, file)
    where = DiscoveryPaths(paths, discovery_id)
    _print(
        {
            "discovery_id": discovery_id,
            "options": where.relative(where.options_path),
            "options_digest": doc.digest,
            "goal_digest": doc.goal_digest,
            "profile_digest": doc.profile_digest,
            "option_count": len(doc.options),
            "option_kinds": [o.kind for o in doc.options],
            "option_support": [{"id": o.id, "support": project_mod.support_of(o.kind)} for o in doc.options],
            "exit_code": 0,
            "reason": None,
        }
    )
    return 0


@discover_app.command("propose")
def propose(
    discovery_id: Annotated[str | None, typer.Option("--id", help="a discovery id: YYYYMMDD-uuid")] = None,
    file: Annotated[
        str | None, typer.Option("--file", help="a JSON file of 3 to 5 options (not under .factory)")
    ] = None,
) -> None:
    """Check a file of options and store it as options.json (3-5, one do-nothing, one non-ML)."""

    def body() -> int:
        missing = [n for n, v in (("id", discovery_id), ("file", file)) if v is None]
        if missing:
            raise DiscoveryError(Reason.invalid_argument, why="required", fields=missing)
        assert discovery_id is not None and file is not None
        return _do_propose(discovery_id, file)

    _handled(body)


def _interactive() -> bool:
    """Whether a person is at a terminal (the digest may then be typed after the option is shown)."""
    return bool(sys.stdin is not None and sys.stdin.isatty() and sys.stdout.isatty())


def _confirm_digest(paths: Any, discovery_id: str, option: str) -> str:
    """At a terminal: show the option's id, kind and title and the digest of the options, and take the
    digest the person types. Not at a terminal: refuse (exit 64) and say where the digest comes from."""
    from mlops_factory.approval.tokens import HumanOperation, refuse_agent_session
    from mlops_factory.discovery import gate

    refuse_agent_session(paths, HumanOperation.discover_decide, subject=discovery_id)
    if not _interactive():
        raise DiscoveryError(
            Reason.options_digest_required,
            why="not_interactive",
            hint="pass_the_options_digest_shown_by_discover_propose",
        )
    shown = gate.describe_option(paths, discovery_id, option)
    sys.stderr.write(
        f"option {shown['option_id']} ({shown['kind']}): {shown['title']}\n"
        f"options digest: {shown['options_digest']}\n"
    )
    return str(typer.prompt("type the options digest to confirm", err=True)).strip()


def _do_decide(discovery_id: str, option: str, options_digest: str | None, actor: str | None) -> int:
    from mlops_factory.approval.tokens import OperationRefused, read_operator_token
    from mlops_factory.discovery import gate
    from mlops_factory.discovery.ids import DiscoveryPaths

    paths = _fpaths()
    try:
        digest = (
            options_digest if options_digest is not None else _confirm_digest(paths, discovery_id, option)
        )
        doc = gate.decide(
            paths,
            discovery_id,
            option,
            options_digest=digest,
            token=read_operator_token,
            claimed_actor=actor,
        )
    except OperationRefused as exc:  # a reason code and a message that never carries a token
        return _stop(exc.code, exc.exit_code, {"message": exc.message})
    where = DiscoveryPaths(paths, discovery_id)
    _print(
        {
            "discovery_id": discovery_id,
            "decision": where.relative(where.decision_path),
            "decision_digest": doc.digest,
            "option_id": doc.option.id,
            "option_kind": doc.option.kind,
            "operator": doc.operator.actor_id,
            "operator_role": doc.operator.role,
            "goal_digest": doc.goal_digest,
            "profile_digest": doc.profile_digest,
            "options_digest": doc.options_digest,
            "exit_code": 0,
            "reason": None,
        }
    )
    return 0


@discover_app.command("decide")
def decide(
    discovery_id: Annotated[str | None, typer.Option("--id", help="a discovery id: YYYYMMDD-uuid")] = None,
    option: Annotated[
        str | None, typer.Option("--option", help="the chosen option: N (1-5) or opt-N")
    ] = None,
    options_digest: Annotated[
        str | None,
        typer.Option(
            "--options-digest",
            help="REQUIRED: sha256:... shown by `discover propose` (typed at a terminal if omitted)",
        ),
    ] = None,
    actor: Annotated[
        str | None, typer.Option("--actor", help="optional label; must equal the authenticated actor")
    ] = None,
) -> None:
    """A PERSON chooses one option (operator token; refused in an agent session). Agents never run this."""

    def body() -> int:
        missing = [n for n, v in (("id", discovery_id), ("option", option)) if v is None]
        if missing:
            raise DiscoveryError(Reason.invalid_argument, why="required", fields=missing)
        assert discovery_id is not None and option is not None
        return _do_decide(discovery_id, option, options_digest, actor)

    _handled(body)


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


def _do_scaffold(
    discovery_id: str,
    template: str,
    data: str,
    target: str | None,
    task: str | None,
    time_column: str | None,
    group_column: str | None,
    exclude: list[str] | None,
    metric: str | None,
    user_column: str | None = None,
    item_column: str | None = None,
    weight_column: str | None = None,
) -> int:
    from mlops_factory.discovery import project as project_mod
    from mlops_factory.discovery.ids import DiscoveryPaths

    if template == "ranking":
        from mlops_factory.discovery import ranking  # noqa: F401 - registers the ranking scaffold on import

    paths = _fpaths()
    doc = project_mod.scaffold(
        paths,
        discovery_id,
        template=template,
        data=data,
        target=target,
        task=task,
        time_column=time_column,
        group_column=group_column,
        exclude=exclude,
        metric=metric,
        user_column=user_column,
        item_column=item_column,
        weight_column=weight_column,
    )
    where = DiscoveryPaths(paths, discovery_id)
    _print(
        {
            "discovery_id": discovery_id,
            "project": where.relative(where.project_path),
            "project_digest": doc.digest,
            "design_digest": doc.design_digest,
            "decision_digest": doc.decision_digest,
            "template": doc.template,
            "option_id": doc.option.id,
            "option_kind": doc.option.kind,
            "task": doc.task,
            "planned_strategy": doc.split.planned_strategy,
            "metric": doc.metric.name,
            "excluded_count": len(doc.columns.exclude),
            "profile_cautions": doc.profile_cautions,
            "exit_code": 0,
            "reason": None,
        }
    )
    return 0


@discover_app.command("scaffold")
def scaffold(
    discovery_id: Annotated[str | None, typer.Option("--id", help="a discovery id: YYYYMMDD-uuid")] = None,
    data: Annotated[
        str | None, typer.Option("--data", help="the table that was profiled (CSV, TSV or Parquet)")
    ] = None,
    target: Annotated[str | None, typer.Option("--target", help="the column to predict (tabular)")] = None,
    template: Annotated[str, typer.Option("--template", help="tabular | ranking")] = "tabular",
    task: Annotated[
        str | None, typer.Option("--task", help="binary | multiclass | regression (default: quick decides)")
    ] = None,
    time_column: Annotated[
        str | None, typer.Option("--time-column", help="split by time order on this column")
    ] = None,
    group_column: Annotated[
        str | None, typer.Option("--group-column", help="keep each group of this column in one split")
    ] = None,
    exclude: Annotated[
        list[str] | None, typer.Option("--exclude", help="a column not to use (repeatable)")
    ] = None,
    metric: Annotated[
        str | None, typer.Option("--metric", help="the primary metric (ranking: ndcg_at_10 | recall_at_10)")
    ] = None,
    user_column: Annotated[
        str | None, typer.Option("--user-column", help="ranking: the user id column")
    ] = None,
    item_column: Annotated[
        str | None, typer.Option("--item-column", help="ranking: the item id column")
    ] = None,
    weight_column: Annotated[
        str | None, typer.Option("--weight-column", help="ranking: an event weight column (optional)")
    ] = None,
) -> None:
    """Make project.json from the option a person chose (needs the decision; tabular or ranking options)."""

    def body() -> int:
        needed = [("id", discovery_id), ("data", data)]
        if template == "tabular":
            needed.append(("target", target))
        missing = [n for n, v in needed if v is None]
        if missing:
            raise DiscoveryError(Reason.invalid_argument, why="required", fields=missing)
        assert discovery_id is not None and data is not None
        return _do_scaffold(
            discovery_id,
            template,
            data,
            target,
            task,
            time_column,
            group_column,
            exclude,
            metric,
            user_column,
            item_column,
            weight_column,
        )

    _handled(body)


def _do_evaluate(
    discovery_id: str, trials: int | None, minutes: int | None, seed: int | None, profile_name: str | None
) -> int:
    from mlops_factory.discovery import evaluate as evaluate_mod
    from mlops_factory.discovery.ids import DiscoveryPaths

    paths = _fpaths()
    project, evaluation, summary = evaluate_mod.evaluate(
        paths, discovery_id, trials=trials, minutes=minutes, seed=seed, profile=profile_name
    )
    where = DiscoveryPaths(paths, discovery_id)
    if project.template == "ranking":
        return _ranking_evaluated(project, evaluation, summary, where)
    payload: dict[str, Any] = {
        "discovery_id": discovery_id,
        "project": where.relative(where.project_path),
        "project_digest": project.digest,
        "quick_run_id": evaluation.run_id,
        "quick_run": evaluation.location,
        "quick_report": evaluation.report,
        "state": evaluation.state,
        "task": summary.get("task"),
        "primary_metric": summary.get("primary_metric"),
        "test_value": summary.get("test_value"),
        "dummy_value": summary.get("dummy_value"),
        "linear_value": summary.get("linear_value"),
        "verdict_vs_dummy": summary.get("verdict_vs_dummy"),
        "verdict_vs_linear": summary.get("verdict_vs_linear"),
        "evaluation_count": len(project.evaluations),
    }
    if evaluation.state != "succeeded":
        err = evaluate_mod.not_succeeded(evaluation)
        return _stop(err.reason, err.exit_code, {**payload, "detail": err.detail})
    _print({**payload, "exit_code": 0, "reason": None})
    return 0


def _ranking_evaluated(project: Any, evaluation: Any, summary: dict[str, Any], where: Any) -> int:
    """The line of `evaluate` for the ranking template: aggregates only."""
    from mlops_factory.discovery import evaluate as evaluate_mod

    payload: dict[str, Any] = {
        "discovery_id": project.discovery_id,
        "project": where.relative(where.project_path),
        "project_digest": project.digest,
        "template": "ranking",
        "run_id": evaluation.run_id,
        "result": evaluation.location,
        "state": evaluation.state,
        "primary_metric": summary.get("primary_metric"),
        "chosen_method": summary.get("chosen_method"),
        "test_value": summary.get("test_value"),
        "popularity_value": summary.get("popularity_value"),
        "difference": summary.get("difference"),
        "verdict_vs_popularity": summary.get("verdict_vs_popularity"),
        "n_users_test": summary.get("n_users_test"),
        "n_users_validation": summary.get("n_users_validation"),
        "catalog_size": summary.get("catalog_size"),
        "evaluation_count": len(project.evaluations),
    }
    if evaluation.state != "succeeded":
        err = evaluate_mod.not_succeeded(evaluation)
        return _stop(err.reason, err.exit_code, {**payload, "detail": err.detail})
    _print({**payload, "exit_code": 0, "reason": None})
    return 0


@discover_app.command("evaluate")
def evaluate(
    discovery_id: Annotated[str | None, typer.Option("--id", help="a discovery id: YYYYMMDD-uuid")] = None,
    trials: Annotated[int | None, typer.Option("--trials", help="search trials in total (1-200)")] = None,
    minutes: Annotated[int | None, typer.Option("--minutes", help="time limit of the quick run")] = None,
    seed: Annotated[int | None, typer.Option("--seed", help="seed")] = None,
    profile_name: Annotated[
        str | None, typer.Option("--profile", help="lite | standard | extended (default lite)")
    ] = None,
) -> None:
    """Run the quick pipeline for the project (dev evaluation only) and record the quick run id."""

    def body() -> int:
        if discovery_id is None:
            raise DiscoveryError(Reason.invalid_argument, why="required", fields=["id"])
        return _do_evaluate(discovery_id, trials, minutes, seed, profile_name)

    _handled(body)


def _do_report(discovery_id: str) -> int:
    from mlops_factory.discovery import report as report_mod
    from mlops_factory.discovery.ids import DiscoveryPaths

    paths = _fpaths()
    report, run = report_mod.make_report(paths, discovery_id)
    where = DiscoveryPaths(paths, discovery_id)
    _print(
        {
            "discovery_id": discovery_id,
            "report": where.relative(where.report_path),
            "report_markdown": where.relative(where.report_md_path),
            "report_digest": report["digest"],
            ("run_id" if report["evaluation"].get("template") == "ranking" else "quick_run_id"): run.run_id,
            "dev_values_optimistic": True,
            "exit_code": 0,
            "reason": None,
        }
    )
    return 0


@discover_app.command("report")
def report(
    discovery_id: Annotated[str | None, typer.Option("--id", help="a discovery id: YYYYMMDD-uuid")] = None,
) -> None:
    """Write the report: dev values, limits, the unverified chain, the online plan, the next decision."""

    def body() -> int:
        if discovery_id is None:
            raise DiscoveryError(Reason.invalid_argument, why="required", fields=["id"])
        return _do_report(discovery_id)

    _handled(body)
