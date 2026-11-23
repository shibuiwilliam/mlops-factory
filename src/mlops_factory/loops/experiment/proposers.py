"""Proposers of the experiment loop (L01): deterministic, and Claude through the H02 adapter.

A proposer answers one question: given the observation (aggregate dev metrics of the incumbent and
of the trials so far, the contract's allowed and forbidden changes, the tunable params with their
current values, the remaining budget), propose one falsifiable hypothesis or stop. It never
decides anything: the controller stores every answer in the ledger (`proposal` events) before
using it, checks it, runs it, and decides from the recomputed dev metric. A stored answer is
replayed after a crash; a proposer is never asked twice for the same proposal.

- `DeterministicProposer`: a fixed list of hypotheses (e.g. from a reviewed file), or, without a
  list, a grid over the tunable params of the model (each numeric param doubled, then halved,
  within its bounds, in the map's order). The n-th answer depends only on n and the stored history.
- `ClaudeProposer`: builds a versioned prompt (`PROMPT_VERSION`) from aggregates only (no rows,
  texts, images, labels or row ids; numbers are metric values, CIs and counts) and the request for
  `harness.claude_adapter.run`: print mode, the answer's JSON schema, no tools, `dontAsk`, a
  per-call USD cap and a wall timeout chosen by the controller from the reserved budget, and an
  empty working directory inside the loop's directory. The controller runs the call (so it can
  stop it on the kill switch) and settles its cost.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from mlops_factory.loops.experiment.hypothesis import SCHEMA, output_schema
from mlops_factory.obs.log import redact

PROMPT_VERSION = "factory.experiment-prompt/v1"
PROMPT_VERSION_SEARCH = "factory.experiment-prompt/v2-search"
"""A search loop (N02): the proposer names search RANGES inside the tunable bounds and what it expects;
an Optuna study picks the points. `PROMPT_VERSION` is unchanged for every other loop."""


@dataclass(frozen=True)
class ProposerContext:
    loop_id: str
    case: str
    model: str
    metric: str
    metric_direction: str  # maximize | minimize
    better: str  # increase | decrease
    unit: str
    allowed_changes: Sequence[str]
    forbidden_changes: Sequence[str]
    space: Sequence[Mapping[str, Any]]  # tunables with current values (scope.space)
    seeds: Sequence[int]
    incumbent: Mapping[str, Any]  # {"trial": n, "metric": {...}}
    history: Sequence[Mapping[str, Any]]  # trials: overrides, outcome, verdict, delta
    refusals: Sequence[Mapping[str, Any]]  # refused proposals: codes
    remaining: Mapping[str, float]
    proposals_so_far: int
    last_trial: int | None = None
    search: bool = False
    """A search loop: the answer proposes `scope.ranges` (the study picks the points)."""
    trials_per_range: int = 0
    ranges: Sequence[Mapping[str, Any]] = ()
    """Ranges already searched in this loop: their bounds, trials so far and whether they are closed."""


@dataclass
class Answer:
    action: str  # propose | stop
    hypothesis: dict[str, Any] | None = None
    assessment: dict[str, Any] | None = None
    reason: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def record(self) -> dict[str, Any]:
        out: dict[str, Any] = {"action": self.action, "reason": _plain(self.reason, 300)}
        if self.hypothesis is not None:
            out["hypothesis"] = redact(self.hypothesis)
        if self.assessment is not None:
            out["assessment"] = redact(self.assessment)
        return out


class Proposer(Protocol):
    kind: str


def _plain(value: object, limit: int) -> str:
    s = " ".join(str(redact(str(value))).split())
    return s if len(s) <= limit else s[: limit - 1] + "~"


def _num(x: Any) -> str:
    return "n/a" if x is None else f"{float(x):.6g}"


# ----------------------------------------------------------------------------- deterministic


class DeterministicProposer:
    kind = "deterministic"

    def __init__(self, hypotheses: Sequence[Mapping[str, Any]] | None = None) -> None:
        self.hypotheses = [dict(h) for h in hypotheses] if hypotheses is not None else None

    @classmethod
    def from_file(cls, path: Path) -> DeterministicProposer:
        data = json.loads(path.read_text(encoding="utf-8"))
        items = data["hypotheses"] if isinstance(data, dict) else data
        return cls(items)

    def answer(self, ctx: ProposerContext) -> Answer:
        if self.hypotheses is not None:
            if ctx.proposals_so_far >= len(self.hypotheses):
                return Answer("stop", reason="the fixed list of hypotheses is exhausted")
            item = dict(self.hypotheses[ctx.proposals_so_far])
            if item.get("action") == "stop":
                return Answer("stop", reason=str(item.get("reason", "listed stop")))
            assessment = item.pop("assessment", None)
            return Answer("propose", hypothesis=item, assessment=assessment)
        if ctx.search:
            return Answer("propose", hypothesis=self.full_range(ctx))
        grid = self.grid(ctx)
        if ctx.proposals_so_far >= len(grid):
            return Answer("stop", reason="the grid over the tunable params is exhausted")
        return Answer("propose", hypothesis=grid[ctx.proposals_so_far])

    @staticmethod
    def full_range(ctx: ProposerContext) -> dict[str, Any]:
        """The deterministic search (no Claude): every tunable param of the model over its whole TUNABLES
        range, the same space the Claude path narrows. The study (not this proposer) picks the points,
        so the two paths are compared on the same machinery (same sampler, seed, budget and stop rules).
        Asked again, it names the same space: the study continues (the controller's trial cap and the
        stagnation limit end the search, never the proposer)."""
        value = ctx.incumbent.get("metric", {}).get("value")
        min_effect = max(abs(float(value)) * 0.01, 1e-6) if isinstance(value, int | float) else 1e-6
        ranges: dict[str, Any] = {}
        for t in ctx.space:
            if t["kind"] == "choice":
                ranges[t["path"]] = {"choices": list(t["choices"])}
            else:
                ranges[t["path"]] = {"low": t["low"], "high": t["high"]}
        return {
            "schema_version": SCHEMA,
            "case": ctx.case,
            "model": ctx.model,
            "observation": f"incumbent {ctx.metric} {_num(value)} on dev",
            "change": f"search the whole tunable range of {ctx.model} ({len(ranges)} param(s))",
            "mechanism": "an Optuna study picks points inside the tunable bounds (deterministic search)",
            "scope": {"ranges": ranges},
            "expected": {"metric": ctx.metric, "direction": ctx.better, "min_effect": min_effect},
            "refute_if": "the dev delta CI upper bound is below the predicted minimum effect",
        }

    @staticmethod
    def grid(ctx: ProposerContext) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        value = ctx.incumbent.get("metric", {}).get("value")
        min_effect = max(abs(float(value)) * 0.01, 1e-6) if isinstance(value, int | float) else 1e-6
        for t in ctx.space:
            cur = t.get("current")
            if t["kind"] == "choice" or not isinstance(cur, int | float) or isinstance(cur, bool):
                continue
            for factor in (2.0, 0.5):
                new: float | int = min(max(cur * factor, t["low"]), t["high"])
                if t["kind"] == "int":
                    new = round(new)
                if new == cur:
                    continue
                out.append(
                    {
                        "schema_version": SCHEMA,
                        "case": ctx.case,
                        "model": ctx.model,
                        "observation": f"incumbent {ctx.metric} {_num(value)} on dev",
                        "change": f"set {t['path']} from {cur} to {new}",
                        "mechanism": f"grid step x{factor:g} on a tunable param ({t['allowed_change']})",
                        "scope": {"params": {t["path"]: new}},
                        "expected": {"metric": ctx.metric, "direction": ctx.better, "min_effect": min_effect},
                        "refute_if": "the dev delta CI upper bound is below the predicted minimum effect",
                    }
                )
        return out


# ----------------------------------------------------------------------------- Claude


class ClaudeProposer:
    kind = "claude"

    def __init__(
        self,
        executable: str = "claude",
        *,
        model: str | None = None,
        permission_mode: str = "dontAsk",
    ) -> None:
        self.executable = executable
        self.model = model
        self.permission_mode = permission_mode

    def prompt(self, ctx: ProposerContext) -> str:
        if ctx.search:
            return self._prompt_search(ctx)
        lines = [
            PROMPT_VERSION,
            "You propose ONE falsifiable experiment for the MLOps Factory experiment loop, or stop.",
            "Answer only with the JSON object of the given schema. You have no tools and need none.",
            "",
            f"Case: {ctx.case}. Model under study: {ctx.model}.",
            f"Dev primary metric: {ctx.metric} ({ctx.metric_direction}; unit: {_plain(ctx.unit, 60)}).",
        ]
        m = ctx.incumbent.get("metric", {})
        lines.append(
            f"Incumbent (trial {ctx.incumbent.get('trial')}): {ctx.metric} = {_num(m.get('value'))} "
            f"(CI {_num(m.get('low'))} .. {_num(m.get('high'))}, {m.get('rows', 'n/a')} dev rows)."
        )
        lines.append("Allowed changes (experiment contract):")
        lines += [f"- {_plain(a, 120)}" for a in ctx.allowed_changes]
        lines.append("Forbidden changes (experiment contract):")
        lines += [f"- {_plain(f, 120)}" for f in ctx.forbidden_changes] or ["- (none listed)"]
        lines.append("Tunable params (the only params you may change; bounds inclusive):")
        for t in ctx.space:
            rng = (
                f"one of {t['choices']}"
                if t["kind"] == "choice"
                else f"{t['kind']} in [{t['low']}, {t['high']}]"
            )
            cur = json.dumps(t.get("current"))
            lines.append(f"- {t['path']} ({rng}); current {cur}; implements: {t['allowed_change']}")
        lines.append(f"Contract seeds for a re-run of a hypothesis (param train.seed): {list(ctx.seeds)}")
        lines.append("Trials so far:" if ctx.history else "Trials so far: none")
        for h in ctx.history:
            d = h.get("delta") or {}
            params = json.dumps(h.get("overrides", {}), sort_keys=True)
            ci = f"CI {_num(d.get('low'))} .. {_num(d.get('high'))}"
            lines.append(
                f"- trial {h['trial']}: params {params}; outcome {h.get('outcome')}; "
                f"hypothesis {h.get('verdict', 'n/a')}; "
                f"delta {_num(d.get('value'))} ({ci}, positive = better)"
            )
        if ctx.refusals:
            lines.append("Refused proposals (never run):")
            lines += [f"- proposal {r['proposal']}: {', '.join(r['codes'])}" for r in ctx.refusals]
        r = ctx.remaining
        minutes = r.get("wall_seconds", 0) / 60
        lines.append(
            f"Remaining budget: trials {int(r.get('trials', 0))}, minutes {minutes:.1f}, "
            f"estimated USD {r.get('llm_usd_estimated', 0):.2f}."
        )
        lines += [
            "",
            "Rules:",
            f'- action "propose": hypothesis.schema_version "{SCHEMA}",',
            f'  case "{ctx.case}", model "{ctx.model}",',
            f'  expected.metric "{ctx.metric}", expected.direction "{ctx.better}", expected.min_effect > 0',
            "  (the smallest improvement you predict, in the metric's unit).",
            "- scope.params: dotted param paths from the list above;",
            "  scope.paths must be empty (this loop changes params only).",
            "- Do not repeat a tested params set. Another contract seed re-runs the same hypothesis.",
            "- The decision is computed from the recomputed dev metric and its CI, never from your text.",
            '  Optionally give "assessment" of the latest trial; it is recorded as a claim and compared.',
            '- action "stop" when no change in the allowed scope is worth a trial.',
        ]
        return "\n".join(lines) + "\n"

    def _prompt_search(self, ctx: ProposerContext) -> str:
        """The search loop's prompt: ranges (inside the bounds) and an expectation, never a point."""
        lines = [
            PROMPT_VERSION_SEARCH,
            "You propose ONE falsifiable search for the MLOps Factory experiment loop, or stop.",
            "You name WHICH params to search, over WHICH range, and what you expect. You never pick a point:",
            f"an Optuna study picks the points inside your ranges ({ctx.trials_per_range} per hypothesis).",
            "Answer only with the JSON object of the given schema. You have no tools and need none.",
            "",
            f"Case: {ctx.case}. Model under study: {ctx.model}.",
            f"Dev primary metric: {ctx.metric} ({ctx.metric_direction}; unit: {_plain(ctx.unit, 60)}).",
        ]
        m = ctx.incumbent.get("metric", {})
        lines.append(
            f"Incumbent (trial {ctx.incumbent.get('trial')}): {ctx.metric} = {_num(m.get('value'))} "
            f"(CI {_num(m.get('low'))} .. {_num(m.get('high'))}, {m.get('rows', 'n/a')} dev rows)."
        )
        lines.append("Allowed changes (experiment contract):")
        lines += [f"- {_plain(a, 120)}" for a in ctx.allowed_changes]
        lines.append("Forbidden changes (experiment contract):")
        lines += [f"- {_plain(f, 120)}" for f in ctx.forbidden_changes] or ["- (none listed)"]
        lines.append("Tunable params (the outer bounds of any range you name; bounds inclusive):")
        for t in ctx.space:
            rng = (
                f"one of {t['choices']}"
                if t["kind"] == "choice"
                else f"{t['kind']} in [{t['low']}, {t['high']}]"
            )
            cur = json.dumps(t.get("current"))
            lines.append(f"- {t['path']} ({rng}); current {cur}; implements: {t['allowed_change']}")
        lines.append("Ranges searched so far:" if ctx.ranges else "Ranges searched so far: none")
        for r in ctx.ranges:
            lines.append(
                f"- proposal {r.get('proposal')}: ranges {json.dumps(r.get('ranges', {}), sort_keys=True)}; "
                f"{r.get('trials', 0)} trial(s)"
            )
        lines.append("Trials so far:" if ctx.history else "Trials so far: none")
        for h in ctx.history:
            d = h.get("delta") or {}
            params = json.dumps(h.get("overrides", {}), sort_keys=True)
            ci = f"CI {_num(d.get('low'))} .. {_num(d.get('high'))}"
            lines.append(
                f"- trial {h['trial']}: params {params}; outcome {h.get('outcome')}; "
                f"hypothesis {h.get('verdict', 'n/a')}; "
                f"delta {_num(d.get('value'))} ({ci}, positive = better)"
            )
        if ctx.refusals:
            lines.append("Refused proposals (never run):")
            lines += [f"- proposal {r['proposal']}: {', '.join(r['codes'])}" for r in ctx.refusals]
        r = ctx.remaining
        minutes = r.get("wall_seconds", 0) / 60
        lines.append(
            f"Remaining budget: trials {int(r.get('trials', 0))}, minutes {minutes:.1f}, "
            f"estimated USD {r.get('llm_usd_estimated', 0):.2f}."
        )
        lines += [
            "",
            "Rules:",
            f'- action "propose": hypothesis.schema_version "{SCHEMA}",',
            f'  case "{ctx.case}", model "{ctx.model}",',
            f'  expected.metric "{ctx.metric}", expected.direction "{ctx.better}", expected.min_effect > 0',
            "  (the smallest improvement you predict at some point of your ranges, in the metric's unit).",
            "- scope.ranges: dotted param paths from the list above, each {low, high} (numbers) or",
            "  {choices} (a subset); a range must lie INSIDE the bounds above.",
            "  Omit low or high to keep that bound.",
            "- scope.params may fix other tunable params to one value;",
            "  a param is a range or a fixed value, not both.",
            "- scope.paths must be empty (this loop changes params only).",
            "- The decision on each searched point is computed from the recomputed dev metric and its CI,",
            "  never from your text. A refuted point does not refute the whole range.",
            '  Optionally give "assessment" of the latest trial; it is recorded as a claim and compared.',
            '- action "stop" when no search in the allowed scope is worth a trial.',
        ]
        return "\n".join(lines) + "\n"

    def request(self, ctx: ProposerContext, *, usd_cap: float, timeout: float, cwd: Path) -> Any:
        from mlops_factory.harness import claude_adapter as ca

        cwd.mkdir(parents=True, exist_ok=True)
        return ca.ClaudeRequest(
            prompt=self.prompt(ctx),
            output_schema=output_schema(ctx.search),
            allowed_tools=(),
            permission_mode=self.permission_mode,
            max_budget_usd=usd_cap,
            timeout_seconds=timeout,
            max_turns=2,
            model=self.model,
            cwd=cwd,
        )

    @staticmethod
    def parse(structured: Mapping[str, Any] | None) -> Answer:
        s = dict(structured or {})
        action = s.get("action")
        if action == "stop":
            return Answer("stop", reason=str(s.get("reason", "")), assessment=s.get("assessment"))
        if action == "propose" and isinstance(s.get("hypothesis"), dict):
            return Answer(
                "propose",
                hypothesis=dict(s["hypothesis"]),
                assessment=s.get("assessment"),
                reason=str(s.get("reason", "")),
            )
        return Answer("invalid", reason="the answer has neither a hypothesis nor a stop")
