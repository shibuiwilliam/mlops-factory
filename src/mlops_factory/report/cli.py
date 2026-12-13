"""`factory report ...` commands (Q04); the main session mounts `app.add_typer(report_app, name="report")`.

Thin wrappers: the logic is in `coverage`, `cards`, `casedriver`, `claude_spend` and `render`, which the
tests drive directly. Heavy imports stay inside the commands so `factory --help` stays fast.
"""

from __future__ import annotations

import json
import os
import platform
from pathlib import Path
from typing import Annotated

import typer

from mlops_factory.cli.case_args import case_callback
from mlops_factory.layout import REPORT_CARDS_DIR, VERIFICATION_REPORT
from mlops_factory.paths import FactoryPaths, find_project_root

report_app = typer.Typer(
    no_args_is_help=True, help="final acceptance: coverage, cards, case runs, report (Q04)"
)
EXIT_FAIL = 1
EXIT_USAGE = 64


def _root() -> Path:
    return find_project_root()


@report_app.command("coverage")
def coverage_cmd(
    as_json: Annotated[bool, typer.Option("--json")] = False,
    out: Annotated[Path | None, typer.Option("--out")] = None,
    strict: Annotated[bool, typer.Option("--strict", help="exit 1 unless every row is verified")] = False,
) -> None:
    """Requirement -> task -> evidence -> current source. A row is verified only on current evidence."""
    from mlops_factory.report.coverage import build_coverage

    cov = build_coverage(_root())
    text = json.dumps(cov.as_dict(), indent=2, ensure_ascii=False) if as_json else cov.markdown()
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    typer.echo(text)
    if strict and any(r.status not in ("verified", "out_of_scope") for r in cov.rows):
        raise typer.Exit(EXIT_FAIL)


@report_app.command("cards")
def cards_cmd(
    case: Annotated[str, typer.Option("--case", callback=case_callback())],
    candidate: Annotated[str, typer.Option("--candidate", help="frozen candidate digest (sha256:...)")],
    out: Annotated[Path, typer.Option("--out")] = Path(REPORT_CARDS_DIR),
) -> None:
    """Model Card and Data Card of one case from its frozen candidate and recorded evidence."""
    from mlops_factory.cases import case_module
    from mlops_factory.lineage.docs import LineageError
    from mlops_factory.lineage.model_card import collect_evidence
    from mlops_factory.report.cards import find_evaluation, write_case_cards

    root = _root()
    paths = FactoryPaths(root).ensure()
    try:
        tracking = case_module(case, "pipeline").open_tracking(root)
        ev = collect_evidence(paths, candidate, tracking, evaluation=find_evaluation(paths, candidate))
        if ev.candidate.case != case:
            raise LineageError(f"candidate is for case {ev.candidate.case}, not {case}")
        cards = write_case_cards(paths, ev, out if out.is_absolute() else root / out)
    except LineageError as exc:
        typer.echo(f"no cards: {exc}", err=True)
        raise typer.Exit(EXIT_FAIL) from exc
    typer.echo(
        json.dumps(
            {
                "case": case,
                "outcome": cards.outcome.decision,
                "model_card": str(cards.model_card),
                "data_card": str(cards.data_card),
            },
            indent=2,
        )
    )


@report_app.command("case")
def case_cmd(
    case: Annotated[str, typer.Option("--case", callback=case_callback())],
    profile: Annotated[str, typer.Option("--profile")] = "lite",
    candidate: Annotated[str | None, typer.Option("--candidate")] = None,
    request_id: Annotated[str | None, typer.Option("--request-id")] = None,
    baseline: Annotated[str | None, typer.Option("--baseline")] = None,
    status: Annotated[bool, typer.Option("--status", help="show the recorded state; run nothing")] = False,
    retry: Annotated[
        bool, typer.Option("--retry", help="run a failed step again (at most 3 attempts)")
    ] = False,
    approve: Annotated[
        str | None, typer.Option("--approve", help="record a human approval of this step")
    ] = None,
    by: Annotated[str | None, typer.Option("--by", help="id of the approving person")] = None,
    role: Annotated[str | None, typer.Option("--role")] = None,
    note: Annotated[str, typer.Option("--note")] = "",
) -> None:
    """Run (or resume) setup -> doctor -> fetch -> check -> demo -> acceptance for one case.

    State is in the control ledger: a finished step is never repeated, an interrupted run continues, and a
    step that needs a person stops as `waiting_human` (exit 75) until `--approve STEP --by ID --role ROLE`."""
    from mlops_factory.control.ledger import Ledger, LedgerError
    from mlops_factory.report.casedriver import CaseDriver, CommandRunner, default_commands

    root = _root()
    paths = FactoryPaths(root).ensure()
    runner = CommandRunner(
        root,
        default_commands(profile, candidate=candidate, request_id=request_id, baseline=baseline),
        paths.reports / "case-runs" / case,
        env={k: v for k, v in os.environ.items() if not k.startswith(("ANTHROPIC_", "CLAUDE"))},
    )
    try:
        with Ledger(paths.control_db) as led:
            driver = CaseDriver(led, runner, profile=profile)
            if approve is not None:
                if not by or not role:
                    typer.echo("--approve needs --by <human-id> and --role <role>", err=True)
                    raise typer.Exit(EXIT_USAGE)
                driver.approve(case, approve, actor_id=by, role=role, note=note)
            result = driver.status(case) if status else driver.run(case, retry_failed=retry)
    except LedgerError as exc:
        typer.echo(f"refused: {exc}", err=True)
        raise typer.Exit(EXIT_FAIL) from exc
    typer.echo(json.dumps(result.as_dict(), indent=2, ensure_ascii=False))
    raise typer.Exit(result.exit_code)


@report_app.command("replay")
def replay_cmd(
    case: Annotated[str, typer.Option("--case", callback=case_callback())] = "anomaly_demo",
    profile: Annotated[str, typer.Option("--profile")] = "lite",
    demo: Annotated[bool, typer.Option("--demo", help="also re-run the demo path")] = False,
) -> None:
    """Re-run smoke (and demo) from the offline cache with the Claude CLI hidden from the child."""
    from mlops_factory.control.ledger import Ledger, LedgerError
    from mlops_factory.report.casedriver import offline_replay

    root = _root()
    paths = FactoryPaths(root).ensure()
    try:
        with Ledger(paths.control_db) as led:
            result = offline_replay(
                led, root, case, profile=profile, steps=("smoke", "demo") if demo else ("smoke",)
            )
    except LedgerError as exc:
        typer.echo(f"refused: {exc}", err=True)
        raise typer.Exit(EXIT_FAIL) from exc
    typer.echo(json.dumps(result.as_dict(), indent=2, ensure_ascii=False))
    raise typer.Exit(result.exit_code)


@report_app.command("render")
def render_cmd(
    out: Annotated[Path, typer.Option("--out")] = Path(VERIFICATION_REPORT),
    cards_dir: Annotated[Path, typer.Option("--cards-dir")] = Path(REPORT_CARDS_DIR),
    measurements: Annotated[Path | None, typer.Option("--measurements", help="Q03 JSON evidence")] = None,
    fault_tests: Annotated[Path | None, typer.Option("--fault-tests", help="Q01 JSON evidence")] = None,
    isolation: Annotated[Path | None, typer.Option("--isolation", help="Q02 JSON evidence")] = None,
) -> None:
    """Write the final verification report. Refuses without every mandatory limit; no evidence = 未実施."""
    from mlops_factory.caseids import ACTIVE_CASES as CASES
    from mlops_factory.control.budget import Budget
    from mlops_factory.control.ledger import Ledger
    from mlops_factory.report import claude_spend
    from mlops_factory.report.cards import CaseCards, Outcome
    from mlops_factory.report.casedriver import CaseDriver, status_only
    from mlops_factory.report.coverage import build_coverage
    from mlops_factory.report.render import EvidenceFile, ReportInputs, ReportRefused, render_report

    root = _root()
    paths = FactoryPaths(root).ensure()
    base = cards_dir if cards_dir.is_absolute() else root / cards_dir
    cards = {}
    for case in CASES:
        m, d = base / case / "model-card.md", base / case / "data-card.md"
        if m.is_file() and d.is_file():
            decision = next(
                (
                    ln.split("`")[1]
                    for ln in m.read_text(encoding="utf-8").splitlines()
                    if ln.startswith("- 結論：`")
                ),
                "unknown",
            )
            cards[case] = CaseCards(case, m, d, Outcome(decision, ""))

    def ev(title: str, path: Path | None, task: str) -> EvidenceFile:
        return EvidenceFile(
            title, None if path is None else (path if path.is_absolute() else root / path), task
        )

    with Ledger(paths.control_db) as led:
        budget = Budget(led)
        runs = {c: CaseDriver(led, status_only, profile="lite").status(c) for c in CASES}
        recorded = {c: r for c, r in runs.items() if any(s.state != "pending" or s.attempts for s in r.steps)}
        spend = claude_spend.summary(led, budget) if budget.limits(claude_spend.SPEND_SCOPE) else None
    inputs = ReportInputs(
        coverage=build_coverage(root),
        cards=cards,
        case_runs=recorded,
        measurements=ev("負荷・資源・再現性の実測", measurements, "Q03"),
        fault_tests=ev("故障試験（crashと整合性）", fault_tests, "Q01"),
        isolation=ev("隔離・セキュリティ検査", isolation, "Q02"),
        spend=spend,
        environment={
            "machine": platform.machine(),
            "platform": platform.platform(),
            "python": platform.python_version(),
        },
    )
    try:
        text = render_report(inputs, root=root)
    except ReportRefused as exc:
        typer.echo(f"report refused: {exc}", err=True)
        raise typer.Exit(EXIT_FAIL) from exc
    target = out if out.is_absolute() else root / out
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    typer.echo(str(target))
