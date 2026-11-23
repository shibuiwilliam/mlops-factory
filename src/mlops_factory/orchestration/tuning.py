"""The link between a search trial and its pipeline workflow (N02, ADR-0068 and ADR-0069).

In a search loop one Optuna trial is one training: one run of the case's pipeline workflow
(`CasePipelineWorkflow`, started by the loop's trial runner in the loop's workspace; the workflow id is
derived from the case, the inputs and the params digest). This module holds no Temporal code: it reads the
record the trial left (`workspace.store_outputs`'s `pipeline` block: engine, workflow id, run id, stage
cache keys) and gives the controller what it writes to the ledger and what it checks.

- `trial_workflow(outputs)`: the typed link of one stored trial (None fields when the run left no record);
- `link_problems(links)`: the ways a set of trials breaks "one trial = one workflow": a trial with no
  workflow id, a trial run by another engine, or two trials with different params sharing one workflow id
  (a workflow id is the idempotency key of its params, so that would mean one training counted twice).
  Two trials with the SAME params digest legitimately share an id (the refused `already_tested` rule makes
  that unreachable in a loop; a reported pair is a defect to look at, never a silent pass).

The payload is ids and digests only (no rows, labels or paths).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

ENGINE = "temporal"


@dataclass(frozen=True)
class TrialWorkflow:
    trial: int
    engine: str | None
    workflow_id: str | None
    run_id: str | None
    disposition: str | None
    stage_cache_keys: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["stage_cache_keys"] = list(self.stage_cache_keys)
        return out


def trial_workflow(trial: int, outputs: Mapping[str, Any] | None) -> TrialWorkflow:
    """The workflow link of the stored outputs of trial `trial` (`outputs["pipeline"]`)."""
    pipe = (outputs or {}).get("pipeline") or {}
    keys = pipe.get("stage_cache_keys") or {}

    def text(v: Any) -> str | None:
        return v if isinstance(v, str) and v else None

    return TrialWorkflow(
        trial=trial,
        engine=text(pipe.get("engine")),
        workflow_id=text(pipe.get("workflow_id")),
        run_id=text(pipe.get("run_id")),
        disposition=text(pipe.get("disposition")),
        stage_cache_keys=tuple(sorted(str(k) for k in keys)) if isinstance(keys, Mapping) else (),
    )


def link_problems(links: Sequence[tuple[TrialWorkflow, str]]) -> list[str]:
    """`links` pairs each trial's workflow link with the digest of the params it ran. Empty: the trials
    are one workflow each."""
    problems: list[str] = []
    seen: dict[str, tuple[int, str]] = {}
    for link, params_digest in links:
        if link.engine != ENGINE:
            problems.append(f"trial {link.trial}: not run by the {ENGINE} pipeline workflow")
        if link.workflow_id is None:
            problems.append(f"trial {link.trial}: no workflow id was recorded")
            continue
        other = seen.get(link.workflow_id)
        if other is not None and other[1] != params_digest:
            problems.append(f"trials {other[0]} and {link.trial} with different params share one workflow id")
        seen.setdefault(link.workflow_id, (link.trial, params_digest))
    return problems
