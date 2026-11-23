"""The experiment loops' memory index (L01): decisions, reasons, hypotheses and evidence runs.

The index is derived from the control ledger, the only memory of the loops (a conversation summary
never is). Every loop is folded (`store.fold`) and turned into entries:

- `observation`: the incumbent's measurement (trial 0) with its run;
- `trial`: a trial's hypothesis (change, mechanism, expected effect, refutation condition, params),
  the outcome (`adopted` / `kept` / `failed`), the hypothesis verdict, the recomputed metric and
  delta with CIs, the reasons, and the evidence run (MLflow run id and trial key in the experiment
  tracking store, the stored dev predictions' digest, the pipeline workflow that made them: its id and
  stage cache keys);
- `range`: a search range a search loop admitted (N02), with how many points were drawn from it;
- `proposal`: a refused proposal (`refused`) with its refusal codes (never run);
- `claim`: a proposer claim that contradicted a stored decision (`claim_refused`);
- `loop`: the loop's end (`frozen` / `kept` / `halted` / `stopped`) with its reason and best trial.

`search` filters by case, request, loop, outcome and a hypothesis query (case-insensitive substring
of the hypothesis' change, mechanism, observation, refutation condition or param paths, or a prefix
of its identity digest). Entries carry ids, params, aggregate metrics and digests only.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from mlops_factory.control.ledger import Ledger
from mlops_factory.loops.experiment import store
from mlops_factory.loops.experiment.store import ExpView

TEXT_FIELDS = ("change", "mechanism", "observation", "refute_if")


def _hyp(view: ExpView, proposal: int) -> dict[str, Any] | None:
    if proposal < 0 or proposal >= len(view.proposals):
        return None
    h = view.proposals[proposal].get("hypothesis")
    return dict(h) if isinstance(h, dict) else None


def _run(result: dict[str, Any] | None) -> dict[str, Any] | None:
    out = (result or {}).get("outputs") or {}
    if not out:
        return None
    return {
        **(out.get("run") or {}),
        "predictions_digest": (out.get("predictions") or {}).get("digest"),
        "predictions_ref": (out.get("predictions") or {}).get("ref"),
        "pipeline": out.get("pipeline"),
    }


def _search(view: ExpView, t: Any) -> dict[str, Any]:
    """The study's record of a search trial (typed JSON of the ledger's `tuning_trial` event), if any."""
    tu = t.admitted.get("tuning")
    if not isinstance(tu, dict):
        return {}
    rec = (view.tuned.get(t.proposal) or {}).get("record") or {}
    return {
        "search": {
            "study_id": tu.get("study_id"),
            "study_trial": tu.get("trial_number"),
            "space_digest": tu.get("space_digest"),
            "state": rec.get("state"),
            "value": rec.get("value"),
            "value_is_optimistic_after_selection": True,
        }
    }


def entries_of(view: ExpView) -> list[dict[str, Any]]:
    base = {"loop": view.loop_id, "case": view.case, "request": view.request}
    out: list[dict[str, Any]] = []
    for n, t in sorted(view.trials.items()):
        if n == 0:
            out.append(
                {
                    **base,
                    "kind": "observation",
                    "trial": 0,
                    "outcome": "observed" if view.observation else "open",
                    "params": t.admitted.get("params"),
                    "metric": (view.observation or {}).get("metric"),
                    "evidence": _run(t.result),
                    "reasons": [],
                }
            )
            continue
        dec = t.decision or {}
        if dec:
            outcome = dec["outcome"]
            reasons = list(dec.get("reasons", []))
        elif t.failed:
            outcome = "failed"
            reasons = [f"failed: {t.failed.get('failure_class')} after {t.failed.get('attempts')} attempt(s)"]
        else:
            outcome, reasons = "open", []
        h = _hyp(view, t.proposal) or {}
        out.append(
            {
                **base,
                "kind": "trial",
                "trial": n,
                "proposal": t.proposal,
                "source": view.proposals[t.proposal].get("source")
                if 0 <= t.proposal < len(view.proposals)
                else None,
                "outcome": outcome,
                "verdict": dec.get("verdict"),
                "hypothesis": h,
                "hypothesis_identity": t.admitted.get("hypothesis_identity"),
                "overrides": t.admitted.get("overrides", {}),
                "rerun_of": t.admitted.get("rerun_of"),
                "attempts": t.attempt,
                "allowed_changes": t.admitted.get("allowed_changes", []),
                "metric": dec.get("metric"),
                "incumbent_trial": dec.get("incumbent_trial"),
                "delta": dec.get("delta"),
                "reasons": reasons,
                "evidence": _run(t.result),
                **_search(view, t),
            }
        )
    for ridx, info in sorted(view.ranges.items()):  # search ranges (N02): where a study searched
        out.append(
            {
                **base,
                "kind": "range",
                "proposal": ridx,
                "outcome": "closed" if info.get("closed") else "open",
                "hypothesis": _hyp(view, ridx) or {},
                "ranges": info.get("ranges"),
                "space_digest": info.get("space_digest"),
                "points": len(info.get("points", [])),
                "reasons": [],
                "evidence": None,
            }
        )
    for r in view.refusals:
        idx = int(r["proposal"])
        out.append(
            {
                **base,
                "kind": "proposal",
                "proposal": idx,
                "source": view.proposals[idx].get("source") if idx < len(view.proposals) else None,
                "outcome": "refused",
                "hypothesis": _hyp(view, idx) or {},
                "reasons": [f"{x['code']}: {x['detail']}" for x in r["refusals"]],
                "evidence": None,
            }
        )
    for c in view.claims:
        out.append(
            {
                **base,
                "kind": "claim",
                "proposal": c.get("proposal"),
                "trial": c.get("trial"),
                "outcome": "claim_refused",
                "hypothesis": _hyp(view, int(c.get("proposal", -1))) or {},
                "reasons": [f"claimed {c.get('claimed')}, stored decision {c.get('measured')}"],
                "evidence": None,
            }
        )
    if view.state in (*store.FINAL, *store.PAUSED):
        fin = view.final or {}
        out.append(
            {
                **base,
                "kind": "loop",
                "outcome": view.state,
                "best_trial": fin.get("best_trial", (view.incumbent or {}).get("trial")),
                "reasons": [str(view.reason)] if view.reason else [],
                "frozen_ref": fin.get("frozen_ref"),
                "frozen_digest": fin.get("frozen_digest"),
                "evidence": None,
            }
        )
    return out


def entries(led: Ledger) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for lid in store.all_loops(led):
        out += entries_of(store.fold(led, lid))
    return out


def _matches_hypothesis(entry: dict[str, Any], query: str) -> bool:
    q = query.casefold()
    h = entry.get("hypothesis") or {}
    texts: Iterable[str] = [str(h.get(f, "")) for f in TEXT_FIELDS]
    params = list(((h.get("scope") or {}).get("params") or {}).keys()) + list(
        (entry.get("overrides") or {}).keys()
    )
    ident = str(entry.get("hypothesis_identity") or "")
    return (
        any(q in t.casefold() for t in texts)
        or any(q in p.casefold() for p in params)
        or (bool(ident) and ident.removeprefix("sha256:").startswith(q.removeprefix("sha256:")))
    )


def search(
    led: Ledger,
    *,
    case: str | None = None,
    hypothesis: str | None = None,
    outcome: str | None = None,
    request: str | None = None,
    loop: str | None = None,
    kind: str | None = None,
) -> list[dict[str, Any]]:
    found = []
    for e in entries(led):
        if case is not None and e["case"] != case:
            continue
        if request is not None and e["request"] != request:
            continue
        if loop is not None and e["loop"] != loop:
            continue
        if outcome is not None and e["outcome"] != outcome:
            continue
        if kind is not None and e["kind"] != kind:
            continue
        if hypothesis is not None and not _matches_hypothesis(e, hypothesis):
            continue
        found.append(e)
    return found
