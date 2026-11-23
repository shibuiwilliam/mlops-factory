"""Observations from O03's replayed drift scenarios (L02). Everything here is simulated.

O03's `Monitor.run` stores each step's DriftReport in a replay workspace and derives the step's label
state from F01's label rule (or from F01's cohorts, for the fraud pattern replayed through the serving
app). `observations(run)` turns the steps into the loop's drift checks: the report by digest in the
workspace, checked at the step's `as_of`, with the label state either as the replay declared it
(`labels="declared"`) or recomputed by the loop from F01's cohorts (`labels="f01"`, for steps whose
predictions and labels are in the project's F01 ledger). A step's global comparison (X21) is also
given when `with_global` is set: the loop records it and never diagnoses it.
"""

from __future__ import annotations

from typing import Any, Literal

from .model import CohortLabels, CoverageSpec, DeclaredLabels, DriftCheck


def observations(
    run: Any,
    *,
    labels: Literal["declared", "f01"] = "declared",
    coverage: CoverageSpec | None = None,
    with_global: bool = False,
) -> list[DriftCheck]:
    """Drift checks of an O03 `ScenarioRun` (its workspace is the report store)."""
    if not run.simulated or run.replay is None:
        raise ValueError("only simulated O03 runs with a replay workspace are replayed here")
    out: list[DriftCheck] = []
    for step in run.steps:
        if labels == "declared":
            lab: DeclaredLabels | CohortLabels = DeclaredLabels(
                status=step.decision.labels.status,
                mature=step.decision.labels.mature,
                pending=step.decision.labels.pending,
            )
        else:
            lab = CohortLabels(coverage=coverage)
        out.append(DriftCheck(at=step.as_of, report=step.report, store=run.replay, labels=lab))
        if with_global and step.global_report is not None:
            out.append(DriftCheck(at=step.as_of, report=step.global_report, store=run.replay, labels=lab))
    return out


__all__ = ["observations"]
