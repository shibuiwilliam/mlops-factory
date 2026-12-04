"""The bounded Claude development loop (H04): one task, one state machine, state in the ledger.

    python -m mlops_factory.loops.dev run TASK [--claude PATH]     (`factory loop TASK`)
    python -m mlops_factory.loops.dev status TASK
    python -m mlops_factory.loops.dev human-resume TASK --reason TEXT [--rebaseline]
    python -m mlops_factory.loops.dev abandon TASK --reason TEXT

`human-resume` and `abandon` are a person's decisions: the person's operator token
(`FACTORY_OPERATOR_TOKEN`, or typed at a hidden prompt; never an argument) authenticates them
(`approval.tokens`, G05). `--actor` / `--role` are optional and must equal the authenticated actor.
They refuse inside an agent session (`loops.refusals`); `run` does not. The loop's Claude child carries
the session markers, so it cannot make a person's decision from inside the loop.

States (`loops.store`, events of entity `dev_loop` in `.factory/control.sqlite`):

    selected -> implementing -> fast_checks -> scenarios -> diff_checks -> done
                    ^               |              |            |
                    +--- fixing <---+--------------+------------+   (a check failed)
    every working state -> stopped        (kill switch; resumes when it is cleared)
                        -> waiting_human  (stop rule, protected change, question; a human resumes)

- Task selection refuses tasks that are done, whose dependencies are not done with evidence, whose
  allowed paths may touch a protected path, or while parallel-development claims exist.
- `implementing` runs Claude as a child process through the H02 adapter (print mode, JSON schema,
  tool allowlist, `dontAsk`, `.claude/loop-settings.json` sandbox, `--max-budget-usd`, wall
  timeout). The kill switch is polled while it runs and the child's process group is stopped.
- Completion is decided only by the harness: its fast checks, the task's verify commands (H01
  evidence, re-judged), the diff check (changes inside the allowed paths, sources unchanged since
  the verify run, the latest evidence file is the loop's own), and `harness.tasks.complete`.
  Claude's report is recorded as a claim; a `done` claim that the checks contradict is a
  `claim_refused` event, and there is no path from `implementing` to `done` around the checks.
- Before every step: the kill switch, the lease, the protected versions pinned at creation
  (`loops.protected`: hooks, prompts, evaluator, task definitions, harness) and the remaining
  wall time. Changes stop the loop; nothing is retried on top of them.
- Stop rules (cumulative per task across processes and conversations, budget scope
  `dev_loop:<TASK>`): the same failure signature twice since the last human decision, more than
  `max_fixes` fixes, `max_minutes` of loop step time, `max_llm_usd_estimated` of estimated cost.
  Limits are the task's budget block capped by `contracts/policy/budgets.yaml` (`dev_loop`); the
  loop only ever lowers a recorded limit. Each Claude call gets an equal share of what is left
  for the attempts that may still run, and holds that share plus the policy's reserve margin.
- A new process resumes the open loop of the task: it takes over the lease of a dead holder,
  stops an orphaned Claude child (pid + start time recorded in the ledger), charges holds left by
  the crash conservatively (a lost call costs its whole hold), and never re-runs a lost call:
  it goes on to the checks.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, NoReturn

import psutil

from mlops_factory.approval.tokens import (
    TOKEN_LIKE,
    HumanActor,
    HumanOperation,
    OperationRefused,
    authorize_human,
    read_operator_token,
)
from mlops_factory.canonical import canonical_bytes, digest_bytes, digest_file, digest_json
from mlops_factory.contracts.base import FactoryModel, Role
from mlops_factory.contracts.tasks import TaskSpec
from mlops_factory.control.budget import Budget, BudgetDenied, load_budget_policy
from mlops_factory.control.ledger import Ledger
from mlops_factory.harness import claude_adapter as ca
from mlops_factory.harness.evidence import latest_evidence
from mlops_factory.harness.tasks import (
    TaskError,
    _dependency_evidence_ok,
    all_tasks,
    complete,
    load_task,
    set_in_progress,
    verify,
)
from mlops_factory.loops import protected, store
from mlops_factory.loops.checks import (
    DEFAULT_FAST_CHECKS,
    CheckResult,
    FastCheck,
    changed_paths,
    changed_python,
    failure,
    outside,
    scenario_items,
)
from mlops_factory.loops.prompt import (
    OUTPUT_SCHEMA,
    TEMPLATE_VERSION,
    feedback_lines,
    load_template,
    plain,
    render,
    safe,
    template_path,
)
from mlops_factory.loops.refusals import ENV_REFUSALS as ENV_REFUSALS  # the one definition (K02)
from mlops_factory.loops.store import LoopBusy, LoopError, LoopView, StaleLoop
from mlops_factory.pathrules import match_any
from mlops_factory.paths import FactoryPaths, ProjectRootError, find_project_root
from mlops_factory.snapshot import take_snapshot

RESULT_SCHEMA = "factory.dev-loop-result/v1"
BASELINE_SCHEMA = "factory.dev-loop-baseline/v1"
USD = "llm_usd_estimated"
EXIT_CODES = {"done": 0, "waiting_human": 1, "refused": 1, "abandoned": 1, "stopped": 75, "busy": 75}
UNAVAILABLE = ("cli_missing", "cli_incompatible", "refused_request")
MAX_CALL_USD = 10.0  # the adapter's own upper bound for --max-budget-usd
TASK_ID = re.compile(r"^[A-Z][0-9]{2}$")
CHANGED_DURING_VERIFY = "source changed during verification"


@dataclass(frozen=True)
class LoopConfig:
    claude: str = "claude"
    actor: str = "dev-loop"
    allowed_tools: tuple[str, ...] = ("Read", "Write", "Edit", "MultiEdit", "Glob", "Grep", "Bash")
    permission_mode: str = "dontAsk"
    model: str | None = None
    fast_checks: tuple[FastCheck, ...] = DEFAULT_FAST_CHECKS
    session: str = "claude"
    poll_seconds: float = 0.25
    kill_grace_seconds: float = 3.0
    max_steps: int = 200
    min_call_usd: float = 0.05
    min_step_seconds: float = 1.0
    # G10 (ADR-0080): "worktree" runs each call in a throwaway copy of the sources under an OS boundary and
    # imports its changes only when every one is inside the task's allowed paths and outside the protected
    # ones; "none" keeps the loop as it was (the agent edits the project in place, the hook screens it).
    isolation: Literal["none", "worktree"] = "none"
    network: Literal["none", "https"] = "https"
    # the agent CLI's own private state it must write inside the boundary
    agent_state: tuple[Path, ...] = ()
    # G14 (ADR-0080, ADR-0082): which coding agent implements. Another agent than Claude Code runs only in the
    # isolated mode, at tier T2, when its adapter's capabilities and the boundary allow it; `agent_cli` is its
    # executable, `agent_keys` the provider keys a person chose to hand it (OpenCode).
    agent: Literal["claude", "codex", "opencode"] = "claude"
    agent_cli: str | None = None
    agent_keys: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.fast_checks:
            raise ValueError("fast checks cannot be skipped: the loop needs at least one")
        if self.permission_mode not in ca.SAFE_PERMISSION_MODES:
            raise ValueError(f"permission mode {self.permission_mode!r} is not allowed")


class DevLoopResult(FactoryModel):
    """The structured task result of one `run` (a view of the ledger, which stays authoritative)."""

    schema_version: Literal["factory.dev-loop-result/v1"]
    task: str
    loop_id: str | None
    state: str
    reason: str | None = None
    detail: dict[str, Any] = {}
    attempts: int = 0
    fixes_used: int = 0
    usage: dict[str, float] = {}
    limits: dict[str, float] = {}
    cost_unknown: bool = False
    failures: list[dict[str, Any]] = []
    claims_refused: list[dict[str, Any]] = []
    evidence: dict[str, Any] | None = None
    protected: dict[str, str] = {}
    prompt_template: dict[str, str] = {}
    chain_ok: bool | None = None
    report: str | None = None

    @property
    def exit_code(self) -> int:
        return EXIT_CODES.get(self.state, 1)


def task_limits(spec: TaskSpec, policy: dict[str, Any]) -> dict[str, float]:
    """The task's budget block, never above the policy's per-task dev-loop caps."""
    per = policy["dev_loop"]["per_task"]
    return {
        "wall_seconds": float(min(spec.budget.max_minutes * 60, per["wall_seconds"])),
        "fixes": float(min(spec.budget.max_fixes, per["fixes"])),
        USD: float(min(spec.budget.max_llm_usd_estimated, per[USD])),
    }


def _lower_only(have: dict[str, float] | None, want: dict[str, float]) -> tuple[dict[str, float], list[str]]:
    if have is None:
        return dict(want), []
    merged = {**have, **{k: min(have.get(k, v), v) for k, v in want.items()}}
    return merged, sorted(k for k, v in want.items() if k in have and v > have[k])


def _rel(root: Path, p: Path) -> str:
    try:
        return p.resolve().relative_to(root).as_posix()
    except ValueError:
        return p.name


def _epoch(iso: str) -> float:
    return datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp()


def _alive(pid: int, create_time: float) -> bool:
    try:
        return abs(psutil.Process(pid).create_time() - create_time) < 0.05
    except psutil.Error:
        return False


def _stop_family(procs: list[psutil.Process], grace: float) -> None:
    """TERM each process (a session leader with its whole group), wait, then KILL what is left."""
    for p in procs:
        with contextlib.suppress(psutil.Error, OSError):
            if os.getsid(p.pid) == p.pid:
                os.killpg(p.pid, signal.SIGTERM)
            else:
                p.terminate()
    _gone, alive = psutil.wait_procs(procs, timeout=grace)
    for p in alive:
        with contextlib.suppress(psutil.Error, OSError):
            if os.getsid(p.pid) == p.pid:
                os.killpg(p.pid, signal.SIGKILL)
            p.kill()


class _Wall:
    """Hold the remaining wall time for one step, then charge what the step really used."""

    def __init__(self, loop: DevLoop, view: LoopView) -> None:
        self.loop, self.key = loop, f"{view.loop_id}:s{view.seq}:wall"

    def __enter__(self) -> _Wall:
        self.hold = max(self.loop.remaining("wall_seconds"), 0.0)
        self.res = self.loop.budget.reserve(
            [self.loop.scope], {"wall_seconds": self.hold}, key=self.key, actor=self.loop.cfg.actor
        )
        self.t0 = time.monotonic()
        return self

    def left(self) -> float:
        return max(self.hold - (time.monotonic() - self.t0), 0.0)

    def __exit__(self, *exc: object) -> None:
        used = round(time.monotonic() - self.t0, 3)
        if self.loop.budget.state(self.res.reservation_id) == "reserved":
            self.loop.budget.settle(
                self.res.reservation_id, {"wall_seconds": used}, actor=self.loop.cfg.actor
            )


# the agent names the loop records (a record written before G14 has none: it was Claude Code)
AGENT_NAMES = {"claude": "claude_code", "codex": "codex", "opencode": "opencode"}


@dataclass(frozen=True)
class _Isolated:
    base: Path
    tree: Any  # agents.worktree.Worktree
    prefix: list[str]
    env: dict[str, str]
    network: str


class DevLoop:
    def __init__(self, root: Path, task_id: str, cfg: LoopConfig | None = None) -> None:
        self.root = root.resolve()
        self.task_id = task_id
        self.cfg = cfg or LoopConfig()
        self.paths = FactoryPaths(self.root)
        self.paths.runtime.mkdir(parents=True, exist_ok=True)
        self.led = Ledger(self.paths.control_db)
        self.budget = Budget(self.led)
        self.scope = f"dev_loop:{task_id}"
        self.session_scope = f"session:{self.cfg.session}"
        self._unguarded = False  # the last call of another agent ran without its guard (G14 review)
        self.owner = f"devloop-{task_id}"
        self.margin = 0.2
        self._cap: ca.CliCapabilities | None = None
        self._trees: dict[str, Path] = {}  # throwaway trees to remove when the loop closes (G10)
        self._agent_caps: Any = None  # another agent's probed capabilities (G14)
        self._spec: TaskSpec | None = None
        self._base_snap: dict[str, str] = {}
        self._pinned: protected.Pinned = {}
        self._forbidden: dict[str, str] = {}
        self._acc = protected.Acceptance()
        self._clean_calls: set[str] = set()  # ended calls seen without a live process once

    def close(self) -> None:
        self._drop_trees()  # an interrupted, lost or failed call leaves nothing behind (G10 review)
        self.led.close()

    def __enter__(self) -> DevLoop:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @property
    def spec(self) -> TaskSpec:
        assert self._spec is not None
        return self._spec

    # ------------------------------------------------------------------ entry point

    def run(self) -> DevLoopResult:
        view, early = self._open()
        if early is not None:
            return early
        try:
            prev = store.acquire_lease(self.led, self.owner)
        except LoopBusy as exc:
            return self._plain_result(
                "busy", view.loop_id if view else None, "loop_busy", {"problems": [str(exc)]}
            )
        try:
            # re-read under the lease: another process may have finished or created a loop meanwhile
            view, early = self._open()
            if early is not None:
                return early
            view = self._create() if view is None else self._resume(view, prev)
            view = self._drive(view)
        finally:
            self._clear_active()
            store.release_lease(self.led)
        return self.result(view)

    def _open(self) -> tuple[LoopView | None, DevLoopResult | None]:
        """(the open loop or None, an early result when nothing may run now)."""
        try:
            self._spec = load_task(self.root, self.task_id)
        except TaskError as exc:
            return None, self._plain_result("refused", None, "unknown_task", {"problems": [plain(exc)]})
        view = store.active(self.led, self.task_id)
        if view is not None and view.state == "waiting_human":
            return view, self.result(view)
        if view is not None and view.state == "stopped" and self.budget.stopped():
            return view, self.result(view)
        if view is not None:
            created = self._created_detail(view.loop_id)
            agent = created.get("agent", "claude_code")  # a loop made before G14 was Claude Code's
            isolation = created.get("isolation", "none")
            if (agent, isolation) != (AGENT_NAMES[self.cfg.agent], self.cfg.isolation):
                return view, self._plain_result(
                    "refused",
                    view.loop_id,
                    "agent_mismatch",
                    {"problems": [f"agent_mismatch: the loop was created for {agent} ({isolation})"]},
                )
        if view is None:
            problems = self.selection_problems()
            if problems:
                self.led.record(
                    "dev_task", self.task_id, "selection_refused", self.cfg.actor, problems=problems
                )
                code = problems[0].split(":", 1)[0]
                return None, self._plain_result("refused", None, code, {"problems": problems})
        return view, None

    # ------------------------------------------------------------------ selection & creation

    def selection_problems(self) -> list[str]:
        spec = self.spec
        out: list[str] = []
        if spec.status == "done":
            out.append(f"already_done: {spec.id}")
        tasks = all_tasks(self.root)
        undone = [
            d
            for d in spec.depends_on
            if d not in tasks or tasks[d].status != "done" or not _dependency_evidence_ok(self.root, d)
        ]
        if undone:
            out.append(f"dependencies_not_done: {undone}")
        from mlops_factory.harness.parallel import list_claims

        claims = sorted(list_claims(self.root))
        if claims:
            out.append(f"parallel_development: claims {claims} exist; the loop needs a quiet checkout")
        overlap = protected.protected_overlap(self.root, list(spec.allowed_paths))
        if overlap:
            out.append(f"allowed_paths_protected: {sorted({a for a, _ in overlap})[:10]}")
        if not (self.root / "contracts/policy/budgets.yaml").is_file():
            out.append("budget_policy_missing: contracts/policy/budgets.yaml")
        if not (self.root / ".claude/loop-settings.json").is_file():
            out.append("loop_settings_missing: .claude/loop-settings.json (the loop's sandbox)")
        if self.cfg.isolation == "worktree":
            out += self._boundary_problems()
        if self.cfg.agent != "claude":
            out += self._agent_problems()
        return out

    def _created_detail(self, loop_id: str) -> dict[str, Any]:
        for e in self.led.events(loop_id):
            if e["kind"] == "created":
                return dict(e["detail"])
        return {}

    def _adapter(self) -> Any:
        """The adapter of another agent than Claude Code (G14)."""
        if self.cfg.agent == "codex":
            from mlops_factory.agents.codex import CodexAdapter

            return CodexAdapter(self.cfg.agent_cli or "codex", root=self.root)
        from mlops_factory.agents.opencode import OpenCodeAdapter

        return OpenCodeAdapter(self.cfg.agent_cli or "opencode", root=self.root, key_env=self.cfg.agent_keys)

    def _agent_problems(self) -> list[str]:
        """Another agent runs only isolated, and only when its capabilities reach T2 under the boundary."""
        from mlops_factory.agents import adapter as ad

        if self.cfg.isolation != "worktree":
            return [f"agent_needs_isolation: {self.cfg.agent} runs only with isolation=worktree (ADR-0080)"]
        from mlops_factory.control.budget import AGENTS_TOTAL_SCOPE, agent_scope, install_agent_budgets

        install_agent_budgets(self.budget, self.root)  # the person's agent limits, if they wrote any
        name = AGENT_NAMES[self.cfg.agent]
        missing = [s for s in (agent_scope(name), AGENTS_TOTAL_SCOPE) if self.budget.limits(s) is None]
        if missing:
            return [
                f"agent_budget_missing: {missing} have no limit; a person sets agents.per_agent.{name} and "
                "agents.total in contracts/policy/budgets.yaml"
            ]
        a = self._adapter()
        try:
            caps = a.probe()
        except ad.AdapterRefused as exc:
            return [f"agent_unavailable: {exc}"]
        self._agent_caps = caps
        call = ad.AgentCall(prompt="", output_schema=OUTPUT_SCHEMA)
        held = ad.Boundary(prefix=(), env={}, holds=True)  # the boundary's own canary is checked above
        why = ad.refusal(caps, call, "T2", held, frozenset(getattr(a, "requires", frozenset())))
        return [] if why is None else [f"agent_refused: {why}"]

    def _boundary_problems(self) -> list[str]:
        """An isolated loop starts only on a boundary shown to hold (G10): the platform has it, and the canary
        probes behave as expected from inside a trial boundary."""
        from mlops_factory.isolation import agent_boundary as ab

        why = ab.available()
        if why is not None:
            return [f"isolation_unavailable: {why}"]
        base = Path(tempfile.mkdtemp(prefix="factory-boundary-check-"))
        try:
            wt, tmp = base / "tree", base / "tmp"
            wt.mkdir()
            tmp.mkdir()
            report = ab.canary(ab.Boundary(self.root, wt, tmp, network=self.cfg.network))
        finally:
            ab.remove(base)
        return [] if report.holds else [f"isolation_not_shown: {report.problems[:5]}"]

    def _install_limits(self) -> dict[str, float]:
        pol = load_budget_policy(self.root)
        src = f"tasks/{self.task_id}.yaml budget, capped by contracts/policy/budgets.yaml v{pol['version']}"
        session = (self.session_scope, {k: float(v) for k, v in pol["dev_loop"]["session"].items()})
        # another agent's scopes are a person's (agents: in budgets.yaml), never filled from Claude's session
        for scope, want in (
            (self.scope, task_limits(self.spec, pol)),
            *([session] if self.cfg.agent == "claude" else []),
        ):
            have = self.budget.limits(scope)
            merged, raised = _lower_only(have, want)
            if merged != have:
                self.budget.set_limits(scope, merged, source=src)
            if raised:  # the loop never raises a limit; an operator does that explicitly
                self.led.record("budget", scope, "raise_ignored", self.cfg.actor, dimensions=raised)
        self.margin = float(pol["dev_loop"].get("reserve_margin_ratio", 0.2))
        return self.limits()

    def _create(self) -> LoopView:
        if self.spec.status != "in_progress":
            set_in_progress(self.root, self.task_id)
            self._spec = load_task(self.root, self.task_id)
        limits = self._install_limits()
        gen = len(store.loops_for(self.led, self.task_id)) + 1
        lid = store.loop_id(self.task_id, gen)
        snap = take_snapshot(self.root)
        self._base_snap = {f["path"]: f["sha256"] for f in snap.files}
        self._acc = self._acceptance()
        self._pinned = protected.capture(self.root, self._acc)
        self._forbidden = protected.forbidden_files(self.root)
        ref, digest = self._write_checkpoint(
            lid,
            "baseline.json",
            {"snapshot": self._base_snap, "protected": self._pinned, "forbidden": self._forbidden},
        )
        _text, tdigest = load_template(self.root)
        return store.create(
            self.led,
            self.task_id,
            actor=self.cfg.actor,
            generation=gen,
            detail={
                "task_spec_digest": self.spec.content_digest(),
                "snapshot_digest": snap.digest,
                "protected": protected.group_digests(self._pinned),
                "baseline_ref": ref,
                "baseline_digest": digest,
                "limits": limits,
                "reserve_margin_ratio": self.margin,
                "prompt_template": {
                    "version": TEMPLATE_VERSION,
                    "digest": tdigest,
                    "path": _rel(self.root, template_path(self.root)),
                },
                "allowed_paths": list(self.spec.allowed_paths),
                "agent": AGENT_NAMES[self.cfg.agent],
                "isolation": self.cfg.isolation,
                "acceptance": self._acc.as_dict(),
                "pid": os.getpid(),
            },
        )

    def _acceptance(self) -> protected.Acceptance:
        return protected.acceptance_of(c for s in self.spec.acceptance_scenarios for c in s.checks)

    def _write_checkpoint(self, lid: str, name: str, body: dict[str, Any]) -> tuple[str, str]:
        d = self.paths.runtime / "dev_loop" / lid
        d.mkdir(parents=True, exist_ok=True)
        data = canonical_bytes({"schema_version": BASELINE_SCHEMA, "loop_id": lid, **body})
        tmp = d / f".{name}.{os.getpid()}.tmp"
        tmp.write_bytes(data)
        os.replace(tmp, d / name)
        return _rel(self.root, d / name), digest_bytes(data)

    def _read_checkpoint(self, ref: str, digest: str) -> dict[str, Any] | None:
        p = self.root / ref
        try:
            data = p.read_bytes()
        except OSError:
            return None
        if digest_bytes(data) != digest:
            return None
        body: dict[str, Any] = json.loads(data)
        return body

    def _load_baseline(self, view: LoopView) -> bool:
        b = view.baseline
        base = self._read_checkpoint(b["baseline_ref"], b["baseline_digest"])
        if base is None:
            return False
        self._base_snap = dict(base["snapshot"])
        self._pinned = {g: dict(v) for g, v in base["protected"].items()}
        self._forbidden = dict(base.get("forbidden", {}))
        if view.forbidden:  # the scan taken after the loop's latest own verify run
            scan = self._read_checkpoint(view.forbidden["ref"], view.forbidden["digest"])
            if scan is None:
                return False
            self._forbidden = dict(scan["forbidden"])
        self._acc = self._acceptance()
        self.margin = float(b.get("reserve_margin_ratio", 0.2))
        return bool(protected.group_digests(self._pinned) == b["protected"])

    # ------------------------------------------------------------------ resume

    def _resume(self, view: LoopView, prev: dict[str, Any] | None) -> LoopView:
        self._install_limits()
        holder = prev if prev and prev["pid"] != os.getpid() else None
        view = self._append(
            view,
            "resumed",
            from_state=view.state,
            previous_pid=holder["pid"] if holder else None,
            pid=os.getpid(),
        )
        # before anything else: no Claude child (or process of a call) of the dead run may keep working
        view = self._stop_call_processes(view)
        if not self._load_baseline(view):
            return self._pause(view, "waiting_human", "checkpoint_tampered", view.state)
        view = self._settle_leftovers(view, holder)
        if view.state == "diff_checks" and self._completed_with_own_evidence(view):
            paused = self._guard(view, completing=True)  # review fix #8: never complete unchecked
            if paused is not None:
                return paused
            return self._transition(view, "done", recovered=True, evidence=(view.evidence or {}).get("ref"))
        if view.state == "stopped" and not self.budget.stopped():
            return self._transition(view, view.resume_to or "fast_checks", resumed_after="kill_switch")
        return view

    def _call_pids(self, view: LoopView) -> list[psutil.Process]:
        """Live processes of this loop's Claude calls: recorded children (pid + start time) and,
        when the adapter provides it, every process carrying a recorded call id."""
        live = getattr(ca, "live_call_processes", None)
        if self.cfg.agent != "claude":  # another agent's calls carry its own call variable (G14)
            from mlops_factory.agents import supervisor

            env_name = self._adapter().call_env

            def live(cid: str) -> list[int]:
                return supervisor.live_call_processes(cid, env_name)

        out: dict[int, psutil.Process] = {}
        ids: set[str] = set()
        for c in view.calls.values():
            child = c.get("claude_child")
            if child and _alive(int(child["pid"]), float(child["create_time"])):
                with contextlib.suppress(psutil.Error):
                    out[int(child["pid"])] = psutil.Process(int(child["pid"]))
            for k in ("claude_child", "claude_result"):
                cid = (c.get(k) or {}).get("call_id")
                if cid:
                    ids.add(str(cid))
        ended = {
            str(c["claude_result"]["call_id"])
            for c in view.calls.values()
            if (c.get("claude_result") or {}).get("call_id")
        }
        if live is not None:
            for cid in sorted(ids - self._clean_calls):
                pids = [int(x) for x in live(cid) if int(x) != os.getpid()]
                for pid in pids:
                    with contextlib.suppress(psutil.Error):
                        out[pid] = psutil.Process(pid)
                if not pids and cid in ended:
                    # nothing carries this ended call's id: nothing can start carrying it later
                    self._clean_calls.add(cid)
        return [out[k] for k in sorted(out)]

    def _stop_call_processes(self, view: LoopView) -> LoopView:
        procs = self._call_pids(view)
        if not procs:
            return view
        _stop_family(procs, self.cfg.kill_grace_seconds)
        for p in procs:
            view = self._append(view, "orphan_stopped", attempt=view.attempt, pid=p.pid)
        return view

    def _protected_diff(self, now: protected.Pinned, *, completing: bool) -> dict[str, list[str]]:
        """Changes to the pinned versions; `completing` allows exactly the two files `complete` wrote."""
        diff = protected.changed(self._pinned, now, self._acc)
        if completing and "tasks" in diff:
            mine = {f"tasks/{self.task_id}.yaml", f"tasks/evidence/{self.task_id}.json"}
            rest = [p for p in diff["tasks"] if p not in mine]
            diff = {g: v for g, v in diff.items() if g != "tasks"} | ({"tasks": rest} if rest else {})
        return diff

    def _completed_with_own_evidence(self, view: LoopView) -> bool:
        p = self.root / "tasks" / "evidence" / f"{self.task_id}.json"
        try:
            data = json.loads(p.read_text())
        except (OSError, ValueError):
            return False
        ev = view.evidence or {}
        return bool(
            load_task(self.root, self.task_id).status == "done"
            and data.get("local_evidence_ref") == ev.get("ref")
            and data.get("status") == "pass"
        )

    def _settle_leftovers(self, view: LoopView, holder: dict[str, Any] | None) -> LoopView:
        """Holds a crashed run left `reserved`: charge what may have been used, release the rest."""
        rows = self.led.conn.execute(
            "SELECT reservation_id, idempotency_key, amounts_json, created_at FROM reservations"
            " WHERE state='reserved' AND idempotency_key LIKE ?",
            (f"{view.loop_id}:%",),
        ).fetchall()
        # holds of calls that may have run / that were admitted but never started
        ran: set[str] = set()
        waiting: set[str] = set()
        for c in view.calls.values():
            adm = c.get("admitted", {})
            ids = {str(adm.get(k)) for k in ("usd_reservation", "fix_reservation") if adm.get(k)}
            (ran if "claude_started" in c and "claude_result" not in c else waiting).update(ids)
        beat = store.last_beat(holder) or time.time()
        done = []
        for r in rows:
            rid, key, hold = r["reservation_id"], r["idempotency_key"], json.loads(r["amounts_json"])
            if key.endswith(":wall"):
                used = min(max(beat - _epoch(r["created_at"]), 0.0), hold["wall_seconds"])
                self.budget.settle(rid, {"wall_seconds": round(used, 3)}, actor=self.cfg.actor)
                done.append({"key": key, "charged": round(used, 3)})
            elif rid in ran:  # the call may have run: charge its whole hold (conservative)
                self.budget.settle(rid, hold, actor=self.cfg.actor)
                done.append({"key": key, "charged": hold})
            elif rid in waiting:  # admitted, never started: the call runs on resume under this hold
                continue
            else:
                self.budget.release(rid, actor=self.cfg.actor, reason="never admitted (crash)")
                done.append({"key": key, "released": True})
        return self._append(view, "crash_settled", reservations=done) if done else view

    # ------------------------------------------------------------------ driver

    def _drive(self, view: LoopView) -> LoopView:
        steps = 0
        while view.state in store.WORKING:
            steps += 1
            if steps > self.cfg.max_steps:
                return self._pause(view, "waiting_human", "step_cap", view.state)
            view = self._step(view)
        return view

    def _step(self, view: LoopView) -> LoopView:
        handlers: dict[str, Callable[[LoopView], LoopView]] = {
            "selected": self._admit,
            "fixing": self._admit,
            "implementing": self._implement,
            "fast_checks": self._fast,
            "scenarios": self._scenarios,
            "diff_checks": self._diff,
        }
        try:
            # the guard is inside the try: an error while checking the guards (e.g. the process scan
            # of the Claude call, regression H02-R2) pauses the loop as a harness error instead of
            # escaping run_loop
            paused = self._guard(view)
            if paused is not None:
                return paused
            return handlers[view.state](view)
        except (StaleLoop, LoopBusy):
            raise
        except Exception as exc:  # noqa: BLE001 - a harness error keeps the state and waits for a human
            view = store.fold(self.led, view.loop_id)
            if view.state not in store.WORKING:
                return view
            if isinstance(exc, BudgetDenied) and self.budget.stopped():  # the switch was set mid-step
                return self._pause(view, "stopped", "kill_switch", view.state)
            return self._pause(
                view,
                "waiting_human",
                "harness_error",
                view.state,
                error=f"{type(exc).__name__}: {plain(exc, 200)}",
            )

    def _guard(self, view: LoopView, *, completing: bool = False) -> LoopView | None:
        """Checked before every step: kill switch, lease, processes of earlier Claude calls,
        protected versions, wall time. `completing`: the task was completed with this loop's own
        evidence before a crash; only the two files `complete` writes may differ in `tasks`."""
        if self.budget.stopped():
            return self._pause(view, "stopped", "kill_switch", view.state)
        if not store.heartbeat(self.led, self.owner):
            raise LoopBusy(f"{view.loop_id}: the loop lease was taken over by another process")
        stray = self._call_pids(view)
        if stray:  # review fix #3: never check (or call again) while a call's process still runs
            return self._pause(
                view, "waiting_human", "stray_processes", view.state, pids=[p.pid for p in stray][:20]
            )
        diff = self._protected_diff(protected.capture(self.root, self._acc), completing=completing)
        if diff:
            return self._pause(
                view,
                "waiting_human",
                "protected_changed",
                view.state,
                groups={g: [safe(p) for p in paths[:20]] for g, paths in diff.items()},
            )
        if not completing and self.remaining("wall_seconds") < self.cfg.min_step_seconds:
            return self._pause(
                view, "waiting_human", "time_budget", view.state, limit=self.limits().get("wall_seconds")
            )
        return None

    # ------------------------------------------------------------------ budget helpers

    def limits(self) -> dict[str, float]:
        return self.budget.limits(self.scope) or {}

    def remaining(self, dim: str) -> float:
        used, _ = self.budget.usage(self.scope)
        return self.limits().get(dim, 0.0) - used.get(dim, 0.0)

    def paid_scopes(self) -> list[str]:
        """Where a call's money is held besides the task: Claude Code's session (as always), or another
        agent's own scope and the all-agents total, whose limits a person sets (G09; G14 review)."""
        if self.cfg.agent == "claude":
            return [self.session_scope]
        from mlops_factory.agents.usage import budget_scopes

        return list(budget_scopes(self.budget, AGENT_NAMES[self.cfg.agent]))

    def _usd_available(self) -> tuple[float, bool]:
        used, unknown = self.budget.usage(self.scope)
        avail = self.limits().get(USD, 0.0) - used.get(USD, 0.0)
        for scope in self.paid_scopes():
            s_used, s_unknown = self.budget.usage(scope)
            s_lim = self.budget.limits(scope) or {}
            avail = min(avail, s_lim.get(USD, 0.0) - s_used.get(USD, 0.0))
            unknown = unknown | s_unknown
        return avail, USD in unknown

    # ------------------------------------------------------------------ steps

    def _admit(self, view: LoopView) -> LoopView:
        """Admit the next Claude call: stop rules, a fix from the budget, the USD hold."""
        attempt, origin = view.attempts, view.state
        if origin == "fixing" and view.recent_failures:
            last = view.recent_failures[-1]
            if sum(f["signature"] == last["signature"] for f in view.recent_failures) >= 2:
                return self._pause(
                    view,
                    "waiting_human",
                    "same_failure_twice",
                    origin,
                    signature=last["signature"],
                    kind=last["kind"],
                )
        with _Wall(self, view):
            try:
                if self.cfg.agent == "claude":
                    self._probe()
                else:  # the selected agent, probed again on every admission (also after a resume)
                    problems = self._agent_problems()
                    if problems:
                        raise OSError(problems[0])
            except (ca.AdapterError, subprocess.TimeoutExpired, OSError) as exc:
                return self._pause(view, "waiting_human", "claude_unavailable", origin, error=plain(exc, 200))
            fix_res = None
            if attempt > 0:
                try:
                    fix_res = self.budget.reserve(
                        [self.scope],
                        {"fixes": 1.0},
                        key=f"{view.loop_id}:a{attempt}:s{view.seq}:fix",
                        actor=self.cfg.actor,
                    )
                except BudgetDenied:
                    return self._pause(
                        view,
                        "waiting_human",
                        "max_fixes",
                        origin,
                        fixes_used=view.fixes,
                        limit=self.limits().get("fixes"),
                    )
            avail, unknown = self._usd_available()
            fixes_left = self.limits().get("fixes", 0.0) - self.budget.usage(self.scope)[0].get("fixes", 0.0)
            share = avail / ((1.0 + max(fixes_left, 0.0)) * (1.0 + self.margin))
            call_cap = min(math.floor(max(share, 0.0) * 1e4) / 1e4, MAX_CALL_USD)

            def refuse(reason: str, **detail: Any) -> LoopView:
                if fix_res is not None:
                    self.budget.release(fix_res.reservation_id, actor=self.cfg.actor, reason=reason)
                return self._pause(view, "waiting_human", reason, origin, **detail)

            if unknown:
                return refuse("cost_unknown")
            if call_cap < self.cfg.min_call_usd:
                return refuse("cost_budget", available_usd=round(avail, 6), limit=self.limits().get(USD))
            hold = round(call_cap * (1.0 + self.margin), 6)
            try:
                usd_res = self.budget.reserve(
                    [self.scope, *self.paid_scopes()],
                    {USD: hold},
                    key=f"{view.loop_id}:a{attempt}:s{view.seq}:usd",
                    actor=self.cfg.actor,
                )
            except BudgetDenied as exc:
                return refuse("cost_budget", available_usd=round(avail, 6), error=plain(exc, 200))
            if fix_res is not None:
                self.budget.settle(fix_res.reservation_id, {"fixes": 1.0}, actor=self.cfg.actor)
            return self._transition(
                view,
                "implementing",
                attempt=attempt,
                usd_cap=call_cap,
                usd_hold=hold,
                usd_available=round(avail, 6),
                usd_reservation=usd_res.reservation_id,
                fix_reservation=fix_res.reservation_id if fix_res else None,
                fixes_left=fixes_left,
            )

    def _probe(self) -> ca.CliCapabilities:
        if self._cap is None:
            self._cap = ca.probe(self.cfg.claude)
        return self._cap

    def _implement(self, view: LoopView) -> LoopView:
        attempt = view.attempt
        call = view.calls.get(attempt, {})
        adm = call["admitted"]
        if "claude_started" in call and "claude_result" not in call:
            # the process that ran this call is gone: never re-run it, check what it left behind
            cid = (call.get("claude_child") or {}).get("call_id")
            view = self._append(
                view, "claude_result", attempt=attempt, lost=True, charged=adm["usd_hold"], call_id=cid
            )
            return self._transition(view, "fast_checks", attempt=attempt, lost=True)
        settings = self.root / ".claude" / "loop-settings.json"
        with _Wall(self, view) as wall:
            template, tdigest = load_template(self.root)
            prev = view.calls.get(attempt - 1, {}).get("claude_result", {})
            last_failure = view.failures[-1] if view.failures else None
            budget = {
                "minutes": wall.left() / 60,
                "fixes": adm["fixes_left"],
                "usd": adm["usd_available"],
                "call_usd": adm["usd_cap"],
            }
            prompt = render(
                template,
                self.spec,
                attempt=attempt,
                max_attempts=1 + int(self.limits().get("fixes", 0)),
                budget=budget,
                feedback=feedback_lines(
                    last_failure if attempt > 0 else None,
                    claimed=prev.get("claimed"),
                    question_asked=prev.get("claimed") == "needs_human",
                    human_resumed=bool(view.failures) and view.epoch_start == len(view.failures),
                    human_rebaselined=view.rebaselined,
                ),
            )
            iso = self._isolate(view.loop_id, attempt) if self.cfg.isolation == "worktree" else None
            req = ca.ClaudeRequest(
                prompt=prompt,
                output_schema=OUTPUT_SCHEMA,
                allowed_tools=self.cfg.allowed_tools,
                permission_mode=self.cfg.permission_mode,
                max_budget_usd=adm["usd_cap"],
                timeout_seconds=max(wall.left(), 1.0),
                model=self.cfg.model,
                settings_path=settings if iso is None else iso.tree.path / ".claude" / "loop-settings.json",
                cwd=self.root if iso is None else iso.tree.path,
                argv_prefix=() if iso is None else tuple(iso.prefix),
                extra_env=() if iso is None else tuple(sorted(iso.env.items())),
            )
            if iso is not None:
                view = self._append(
                    view, "isolated_tree", attempt=attempt, files=len(iso.tree.baseline), network=iso.network
                )
            self._write_active(view, attempt, budget)
            view = self._append(
                view,
                "claude_started",
                attempt=attempt,
                agent=AGENT_NAMES[self.cfg.agent],
                prompt_sha256=digest_bytes(prompt.encode()),
                prompt_chars=len(prompt),
                template_digest=tdigest,
                usd_cap=adm["usd_cap"],
                timeout_seconds=round(req.timeout_seconds, 3),
                settings=_rel(self.root, settings),
            )
            on_start = self._on_start(view.loop_id, attempt)
            if self.cfg.agent == "claude":
                cap = self._probe()
                version = cap.version

                def call() -> Any:
                    return ca.run(cap, req, on_start=on_start)

            else:  # another agent, through the adapter interface at T2 under the boundary (G14)
                version = self._agent_caps.version if self._agent_caps is not None else "unknown"

                def call() -> Any:
                    return self._run_agent(req, iso, on_start)

            try:
                res, interrupted, view = self._watched(call, view)
            finally:
                self._clear_active()
            view = store.fold(self.led, view.loop_id)  # `on_start` appended from the call's thread
        assert isinstance(res, ca.ClaudeResult)
        call_id = getattr(res, "call_id", None)
        stray = [int(x) for x in (getattr(res, "stray_pids", None) or [])]
        charged, unknown = self._settle_call(adm, res, interrupted)
        structured = res.structured or {}
        claimed = structured.get("status") if res.ok else None
        summary = str(structured.get("summary", ""))
        view = self._append(
            view,
            "claude_result",
            attempt=attempt,
            agent=AGENT_NAMES[self.cfg.agent],
            agent_version=safe(version, 80),
            ok=res.ok,
            error_class=res.error_class,
            interrupted=interrupted,
            cost_usd=res.cost_usd,
            cost_unknown=res.cost_unknown,
            charged=charged,
            charged_unknown=unknown,
            duration_seconds=round(res.duration_seconds, 3),
            num_turns=res.num_turns if isinstance(res.num_turns, int) else None,
            claimed=claimed,
            summary_sha256=digest_bytes(summary.encode()),
            summary_chars=len(summary),
            claimed_changed_paths=len(structured.get("changed_paths") or []),
            claimed_checks=len(structured.get("checks_claimed") or []),
            unsupported_optional=[safe(f, 40) for f in res.unsupported_optional],
            call_id=safe(call_id, 64) if call_id else None,
            stray_pids=stray[:20],
        )
        if interrupted:
            return self._pause(view, "stopped", "kill_switch", "fast_checks", during="implementing")
        if iso is not None and self._unguarded:
            self._unguarded = False
            self._trees.pop(str(iso.base), None)
            return self._pause(
                view, "waiting_human", "agent_unguarded", "fixing", tree=str(iso.base), agent=self.cfg.agent
            )
        if iso is not None and stray:
            # never import while a process of the call may still change the tree (G10 review): a person looks
            self._trees.pop(str(iso.base), None)
            return self._pause(
                view, "waiting_human", "stray_processes", "fast_checks", pids=stray[:20], tree=str(iso.base)
            )
        if iso is not None:
            view, refused = self._import_isolated(view, iso, attempt)
            if refused is not None:
                return refused
        if stray:  # processes the call started outlived it and could not be stopped
            return self._pause(view, "waiting_human", "stray_processes", "fast_checks", pids=stray[:20])
        if not res.ok:
            if res.error_class in UNAVAILABLE:
                f = failure("claude", [f"claude:{res.error_class}"], attempt)
                return self._pause(view, "waiting_human", "claude_unavailable", "fixing", failure=f)
            if res.error_class == "timeout":  # it ran out of wall time: the guard decides on the checks
                return self._transition(view, "fast_checks", attempt=attempt, claude_timeout=True)
            return self._fail(view, "claude", [f"claude:{res.error_class}"])
        if claimed == "needs_human":
            q = plain(structured.get("question") or summary, 500)
            ref, digest = self._write_checkpoint(view.loop_id, f"question-a{attempt}.json", {"question": q})
            return self._pause(
                view, "waiting_human", "spec_unclear", "fixing", question_ref=ref, question_digest=digest
            )
        return self._transition(view, "fast_checks", attempt=attempt, claimed=claimed)

    def _run_agent(self, req: ca.ClaudeRequest, iso: _Isolated | None, on_start: Any) -> ca.ClaudeResult:
        """One call of another agent at T2 under the boundary; its result in the loop's result shape."""
        from mlops_factory.agents import adapter as ad

        if iso is None or self._agent_caps is None:
            return ca.ClaudeResult(
                ok=False,
                structured=None,
                cost_usd=None,
                cost_unknown=True,
                num_turns=None,
                session_id=None,
                duration_seconds=0.0,
                exit_code=None,
                error_class="refused_request",
                error="another agent runs only isolated, after its capabilities were checked",
            )
        call = ad.AgentCall(
            prompt=req.prompt,
            output_schema=dict(req.output_schema),
            allowed_tools=("shell", "apply_patch"),
            permission_mode="dontAsk",
            max_budget_usd=req.max_budget_usd,
            timeout_seconds=req.timeout_seconds,
            model=req.model,
            cwd=req.cwd,
        )
        boundary = ad.Boundary(prefix=tuple(iso.prefix), env=dict(iso.env), holds=True)
        r = ad.run_agent(
            self._adapter(), self._agent_caps, call, tier="T2", boundary=boundary, on_start=on_start
        )
        ec = r.error_class
        started = r.call_id is not None
        if ec == "capability_missing" and started:
            # it ran, but without its guard (e.g. Codex did not load the project's hook): charged as a call,
            # never imported (G14 review)
            self._unguarded = True
            ec = "cli_error"
        return ca.ClaudeResult(
            ok=r.ok,
            structured=dict(r.structured) if r.structured is not None else None,
            cost_usd=r.cost_usd,
            cost_unknown=r.cost_unknown,
            num_turns=r.num_turns,
            session_id=r.session_id,
            duration_seconds=r.duration_seconds,
            exit_code=r.exit_code,
            # a capability that went missing at the call is "unavailable" to the loop (a person looks)
            error_class="refused_request" if ec == "capability_missing" else ec,
            error=r.error,
            unsupported_optional=list(r.unsupported_optional),
            argv=list(r.argv),
            call_id=r.call_id,
            stray_pids=list(r.stray_pids),
        )

    def _isolate(self, lid: str, attempt: int) -> _Isolated:
        """A fresh copy of the sources outside the project, and the boundary around the call (G10)."""
        from mlops_factory.agents import worktree
        from mlops_factory.isolation import agent_boundary as ab

        base = Path(tempfile.mkdtemp(prefix=f"factory-agent-{lid[:12]}-a{attempt}-"))
        tree = worktree.create(self.root, base / "tree")
        tmp = base / "tmp"
        tmp.mkdir()
        # the agent's own state is private to this call: never the user's ~/.claude, whose settings, hooks and
        # memory run later outside any boundary (G10 review). Authentication must work from a fresh directory.
        config = base / "claude-config"
        config.mkdir()
        homes = (config, *(p for p in self.cfg.agent_state if p.exists()))
        boundary = ab.Boundary(self.root, tree.path, tmp, network=self.cfg.network, agent_homes=homes)
        ab.link_environment(boundary)
        profile = boundary.write_profile(base / "boundary.sb")
        env = {**ab.child_env(boundary), "CLAUDE_CONFIG_DIR": str(config)}
        self._trees[str(base)] = base
        return _Isolated(base, tree, boundary.wrap([], profile), env, self.cfg.network)

    def _drop_trees(self) -> None:
        """Remove every throwaway tree this loop made and did not keep for a person."""
        from mlops_factory.isolation import agent_boundary as ab

        for base in list(self._trees.values()):
            ab.remove(base)
        self._trees.clear()

    def _import_isolated(
        self, view: LoopView, iso: _Isolated, attempt: int
    ) -> tuple[LoopView, LoopView | None]:
        """Apply the call's changes to the project only if every one is acceptable; else keep the tree for a
        person and stop (G10-S1: a change outside the allowed paths or to a protected path never lands)."""
        from mlops_factory.agents import worktree

        result = worktree.import_changes(self.root, iso.tree, list(self.spec.allowed_paths))
        if not result.ok:
            self._trees.pop(str(iso.base), None)  # kept for a person to look at
            refused = [f"{safe(p, 120)}:{why}" for p, why in result.refused[:20]]
            view = self._append(view, "isolated_import", attempt=attempt, applied=0, refused=refused)
            return view, self._pause(
                view,
                "waiting_human",
                "isolation_refused",
                "fixing",
                refused=refused,
                tree=str(iso.base),
            )
        view = self._append(
            view,
            "isolated_import",
            attempt=attempt,
            applied=len(result.applied),
            paths=[safe(c.path, 120) for c in result.applied[:50]],
            refused=[],
        )
        worktree.remove(iso.tree)
        from mlops_factory.isolation import agent_boundary as ab

        ab.remove(iso.base)
        self._trees.pop(str(iso.base), None)
        return view, None

    def _on_start(self, lid: str, attempt: int) -> Callable[[int, float, str], None]:
        """Record the Claude child and its call id in the ledger before the call proceeds (review
        fix #4): the adapter calls this before it sends the prompt, so even a loop that dies at once
        leaves what resume needs to stop the child and every process carrying the call id.

        Runs on the call's thread, so it uses its own connection; the ledger CAS orders it."""

        def record(pid: int, create_time: float, call_id: str) -> None:
            with Ledger(self.paths.control_db) as led:
                v = store.fold(led, lid)
                store.append(
                    led,
                    v,
                    "claude_child",
                    self.cfg.actor,
                    detail={
                        "attempt": attempt,
                        "pid": int(pid),
                        "create_time": float(create_time),
                        "call_id": safe(call_id, 64),
                        "via": "on_start",
                    },
                )

        return record

    def _settle_call(
        self, adm: dict[str, Any], res: ca.ClaudeResult, interrupted: bool
    ) -> tuple[float, bool]:
        rid, hold = adm["usd_reservation"], float(adm["usd_hold"])
        if self.budget.state(rid) != "reserved":
            return 0.0, False
        if not interrupted and res.error_class in UNAVAILABLE:
            self.budget.release(rid, actor=self.cfg.actor, reason=f"call not started ({res.error_class})")
            return 0.0, False
        if not interrupted and res.cost_usd is not None:
            self.budget.settle(rid, {USD: res.cost_usd}, actor=self.cfg.actor)
            return res.cost_usd, False
        # interrupted: the CLI never reported; it was capped at the hold, which is charged in full.
        # A finished call without a cost: charge the hold and mark it unknown (W03 poisons the scope).
        unknown = [] if interrupted else [USD]
        self.budget.settle(rid, {USD: hold}, actor=self.cfg.actor, unknown=unknown)
        return hold, bool(unknown)

    def _forbidden_items(self) -> list[str]:
        found = protected.forbidden_changes(self._forbidden, protected.forbidden_files(self.root))
        return [f"forbidden bytecode, extension or path-hook file, remove it:{p}" for p in found]

    def _fast(self, view: LoopView) -> LoopView:
        forbidden = self._forbidden_items()  # review fix #2: before anything imports them
        if forbidden:
            return self._fail(view, "diff", forbidden)
        with _Wall(self, view) as wall:
            snap = take_snapshot(self.root)
            changed = changed_paths(self._base_snap, {f["path"]: f["sha256"] for f in snap.files})
            py = changed_python(self.root, changed, list(self.spec.allowed_paths))
            results: list[CheckResult] = []

            def run_all() -> None:
                for chk in self.cfg.fast_checks:
                    results.append(chk.run(self.root, py, wall.left()))

            _none, interrupted, view = self._watched(run_all, view)
        view = self._append(
            view,
            "checks",
            step="fast_checks",
            attempt=view.attempt,
            changed_files=len(changed),
            python_files=len(py),
            results=[r.summary() for r in results],
        )
        if interrupted:
            return self._pause(view, "stopped", "kill_switch", "fast_checks", during="fast_checks")
        failed = [r for r in results if r.failed]
        if failed:
            return self._fail(view, "fast", [i for r in failed for i in r.items])
        return self._transition(view, "scenarios", attempt=view.attempt)

    def _scenarios(self, view: LoopView) -> LoopView:
        with _Wall(self, view) as wall:
            out, interrupted, view = self._watched(
                lambda: verify(self.root, self.task_id, timeout=max(wall.left(), 1.0)), view
            )
        if interrupted:
            return self._pause(view, "stopped", "kill_switch", "scenarios", during="scenarios")
        rec, path = out.record, out.path
        ok, items = scenario_items(rec)
        # H01's verify purges the project's __pycache__ and its own run compiles it again: what is
        # there now is the harness's; anything new before the next check is not
        self._forbidden = protected.forbidden_files(self.root)
        fref, fdigest = self._write_checkpoint(
            view.loop_id, f"forbidden-s{view.seq}.json", {"forbidden": self._forbidden}
        )
        view = self._append(
            view,
            "evidence",
            attempt=view.attempt,
            forbidden_ref=fref,
            forbidden_digest=fdigest,
            ref=_rel(self.root, path),
            digest=digest_file(path),
            status=rec.status,
            rejudged="pass" if ok else "fail",
            source_digest=rec.source_digest,
            task_spec_digest=rec.task_spec_digest,
            scenarios=[
                {
                    "id": s.id,
                    "status": s.status,
                    "tests_matched": s.tests_matched,
                    "tests_passed": s.tests_passed,
                }
                for s in rec.scenarios
            ],
        )
        if any(str(r).startswith(CHANGED_DURING_VERIFY) for r in rec.reasons):
            # something changed the sources while the checks ran (H01 compares a second snapshot)
            return self._pause(
                view, "waiting_human", "protected_changed", "scenarios", during="verification", groups={}
            )
        if not ok:
            return self._fail(view, "scenario", items)
        return self._transition(view, "diff_checks", attempt=view.attempt, evidence=_rel(self.root, path))

    def _diff(self, view: LoopView) -> LoopView:
        with _Wall(self, view):
            forbidden = self._forbidden_items()
            if forbidden:
                return self._fail(view, "diff", forbidden)
            snap = take_snapshot(self.root)
            changed = changed_paths(self._base_snap, {f["path"]: f["sha256"] for f in snap.files})
            out = outside(changed, list(self.spec.allowed_paths))
            if out:
                return self._fail(view, "diff", [f"changed outside the allowed paths:{p}" for p in out])
            ev = view.evidence or {}
            if ev.get("rejudged") != "pass":
                return self._fail(view, "diff", ["no passing evidence from this loop's own verify run"])
            found = latest_evidence(self.paths.evidence / self.task_id)
            if (
                found is None
                or _rel(self.root, found[0]) != ev["ref"]
                or digest_file(found[0]) != ev["digest"]
            ):
                return self._pause(
                    view,
                    "waiting_human",
                    "evidence_tampered",
                    "scenarios",
                    expected=ev.get("ref"),
                    latest=_rel(self.root, found[0]) if found else None,
                )
            if snap.digest != ev["source_digest"]:  # nothing of the loop's ran in between: stop
                return self._pause(
                    view,
                    "waiting_human",
                    "protected_changed",
                    "scenarios",
                    during="after_verification",
                    groups={},
                )
            new = protected.new_acceptance(self._pinned, protected.capture(self.root, self._acc), self._acc)
            if new:  # review fix #1: tests the task wrote itself are reviewed by a human first
                return self._pause(
                    view,
                    "waiting_human",
                    "new_acceptance_tests",
                    "diff_checks",
                    files=[safe(p) for p in new[:20]],
                    note="new acceptance tests need human review",
                )
            try:
                summary = complete(self.root, self.task_id)
            except TaskError as exc:
                return self._pause(
                    view, "waiting_human", "completion_refused", "diff_checks", error=plain(exc, 300)
                )
        return self._transition(
            view, "done", evidence=ev["ref"], summary=_rel(self.root, summary), changed_files=len(changed)
        )

    # ------------------------------------------------------------------ transitions & events

    def _append(self, view: LoopView, kind: str, **detail: Any) -> LoopView:
        return store.append(self.led, view, kind, self.cfg.actor, detail=detail)

    def _transition(self, view: LoopView, to: str, **detail: Any) -> LoopView:
        return store.append(self.led, view, "transition", self.cfg.actor, to_state=to, detail=detail)

    def _pause(self, view: LoopView, state: str, reason: str, resume_to: str, **detail: Any) -> LoopView:
        return self._transition(view, state, reason=reason, resume_to=resume_to, **detail)

    def _fail(self, view: LoopView, kind: str, items: list[str]) -> LoopView:
        f = failure(kind, items, view.attempt)
        claimed = view.calls.get(view.attempt, {}).get("claude_result", {}).get("claimed")
        if claimed == "done":
            view = self._append(
                view,
                "claim_refused",
                attempt=view.attempt,
                claimed="done",
                harness=kind,
                signature=f["signature"],
            )
        return self._transition(view, "fixing", failure=f)

    # ------------------------------------------------------------------ supervision of one step

    def _watched(self, fn: Callable[[], Any], view: LoopView) -> tuple[Any, bool, LoopView]:
        """Run `fn` in a worker thread; meanwhile heartbeat and honour the stop flag."""
        t0 = time.time()
        box: dict[str, Any] = {}

        def target() -> None:
            try:
                box["value"] = fn()
            except BaseException as exc:  # noqa: BLE001 - re-raised in the caller's thread
                box["error"] = exc

        th = threading.Thread(target=target, name="dev-loop-step", daemon=True)
        th.start()
        interrupted, beat = False, time.monotonic()
        while th.is_alive():
            th.join(self.cfg.poll_seconds)
            if not th.is_alive():
                break
            if time.monotonic() - beat >= 1.0:
                store.heartbeat(self.led, self.owner)
                beat = time.monotonic()
            if not interrupted and self.budget.stopped():
                interrupted = True
                _stop_family(self._children_since(t0), self.cfg.kill_grace_seconds)
        th.join()
        if "error" in box:
            raise box["error"]
        return box.get("value"), interrupted, view

    @staticmethod
    def _children_since(t0: float) -> list[psutil.Process]:
        out = []
        for c in psutil.Process().children(recursive=True):
            with contextlib.suppress(psutil.Error):
                if c.create_time() >= t0 - 0.5:
                    out.append(c)
        return out

    # ------------------------------------------------------------------ hooks' view of the loop

    def _write_active(self, view: LoopView, attempt: int, budget: dict[str, float]) -> None:
        """`.factory/runtime/active_task.json`: puts the project's hooks into loop mode (H02)."""
        data = {
            "schema_version": "factory.active-task/v1",
            "task_id": self.task_id,
            "mode": "loop",
            "loop_id": view.loop_id,
            "attempt": attempt,
            "allowed_paths": list(self.spec.allowed_paths),
            "budget": {
                "minutes_left": round(budget["minutes"], 1),
                "fixes_left": int(budget["fixes"]),
                "usd_left_estimated": round(budget["usd"], 4),
            },
            # the controller verifies after the child exits; the sandbox cannot write evidence
            "require_evidence_on_stop": False,
            "pid": os.getpid(),
        }
        p = self.paths.runtime / "active_task.json"
        tmp = p.with_name(f".active_task.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(data, indent=1))
        os.replace(tmp, p)

    def _clear_active(self) -> None:
        p = self.paths.runtime / "active_task.json"
        with contextlib.suppress(OSError, ValueError):
            if json.loads(p.read_text()).get("loop_id", "").startswith(self.owner + "-"):
                p.unlink()

    # ------------------------------------------------------------------ results

    def _plain_result(
        self, state: str, lid: str | None, reason: str, detail: dict[str, Any]
    ) -> DevLoopResult:
        return DevLoopResult(
            schema_version=RESULT_SCHEMA,
            task=self.task_id,
            loop_id=lid,
            state=state,
            reason=reason,
            detail=detail,
        )

    def result(self, view: LoopView) -> DevLoopResult:
        used, unknown = self.budget.usage(self.scope)
        res = DevLoopResult(
            schema_version=RESULT_SCHEMA,
            task=self.task_id,
            loop_id=view.loop_id,
            state=view.state,
            reason=view.reason,
            detail=dict(view.pause_detail),
            attempts=view.attempts,
            fixes_used=view.fixes,
            usage={k: round(v, 6) for k, v in used.items()},
            limits=self.limits(),
            cost_unknown=bool(unknown),
            failures=[
                {
                    "attempt": f["attempt"],
                    "kind": f["kind"],
                    "signature": f["signature"],
                    "items": len(f["items"]),
                }
                for f in view.failures
            ],
            claims_refused=view.claims,
            evidence=view.evidence,
            protected=dict(view.baseline.get("protected", {})),
            prompt_template=dict(view.baseline.get("prompt_template", {})),
            chain_ok=self.led.verify_chain() == [],
        )
        d = self.paths.reports / "dev_loop" / self.task_id
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"{view.loop_id}.json"
        res = res.model_copy(update={"report": _rel(self.root, path)})
        path.write_text(json.dumps(res.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n")
        return res


# ---------------------------------------------------------------------------- public API


def run_loop(root: Path, task_id: str, cfg: LoopConfig | None = None) -> DevLoopResult:
    with DevLoop(root, task_id, cfg) as loop:
        return loop.run()


def _authorize_person(
    root: Path,
    task_id: str,
    operation: HumanOperation,
    *,
    token: str | Callable[[], str] | None,
    reason: str,
    actor: str | None,
    role: str | None,
) -> HumanActor:
    """The authenticated person who decides about the task's loop (`approval.tokens.authorize_human`):
    outside an agent session, a registered human actor's token; the labels given must equal that actor."""
    if not reason.strip():
        raise LoopError("refused (reason_required): a reason is required")
    if TOKEN_LIKE.search(reason):
        raise LoopError("refused (reason_refused): the reason looks like a token; it was not recorded")
    try:
        return authorize_human(
            FactoryPaths(root.resolve()),
            operation,
            token,
            claimed_actor=actor,
            claimed_role=role,
            subject=task_id,
        )
    except OperationRefused as exc:
        raise LoopError(f"refused ({exc.code}): {exc.message}") from exc


def human_resume(
    root: Path,
    task_id: str,
    *,
    reason: str,
    token: str | Callable[[], str] | None = None,
    actor: str | None = None,
    role: str | None = None,
    rebaseline: bool = False,
) -> LoopView:
    """A human decision ends `waiting_human`; the loop continues from the state it recorded.

    - Protected files must equal the pinned versions, unless the human reviewed the change and
      passes `rebaseline`: then the current protected versions are pinned and the diff baseline
      takes the current state of every file outside the allowed paths (inside them the loop-start
      state stays, so the task's own changes are still checked); a `baseline_reset` event records
      the old and new digests and the re-baselined paths (review fix #7).
    - `new_acceptance_tests`: the human reviewed the tests the task wrote; they are pinned.

    The person is authenticated by their operator token (`token`, or a function that obtains it);
    `actor` and `role` are optional labels that must equal the authenticated actor, and the events
    record the authenticated actor. Refused: inside an agent session, agent/service roles, the loops'
    own actor names. Every decision is an audited ledger event. Not a security boundary (native
    profile: an agent of the same OS user that can read a person's token can use it)."""
    person = _authorize_person(
        root,
        task_id,
        HumanOperation.loop_resume,
        token=token,
        reason=reason,
        actor=actor,
        role=role,
    )
    who = f"human:{safe(person.actor_id, 80)}"
    with DevLoop(root, task_id) as loop:
        view = store.active(loop.led, task_id)
        if view is None or view.state != "waiting_human":
            raise LoopError(f"{task_id}: no loop is waiting for a human")
        if view.reason == "checkpoint_tampered":
            raise LoopError(
                f"{view.loop_id}: its checkpoint does not verify; abandon it and start a new loop"
            )
        loop._spec = load_task(loop.root, task_id)
        if not loop._load_baseline(view):
            raise LoopError(f"{view.loop_id}: its checkpoint does not verify")
        now = protected.capture(loop.root, loop._acc)
        detail: dict[str, Any] = {
            "actor": safe(person.actor_id, 80),
            "role": person.role.value,
            "reason": plain(reason, 300),
            "decides": view.reason,
            "rebaseline": rebaseline,
        }
        pinned: protected.Pinned | None = None
        snapshot = loop._base_snap
        reset: dict[str, Any] = {}
        if rebaseline:
            pinned = now
            current = {f["path"]: f["sha256"] for f in take_snapshot(loop.root).files}
            allowed = list(loop.spec.allowed_paths)
            snapshot = {p: d for p, d in loop._base_snap.items() if match_any(p, allowed)}
            snapshot |= {p: d for p, d in current.items() if not match_any(p, allowed)}
            moved = changed_paths(loop._base_snap, snapshot)
            reset = {
                "protected_changed": {
                    g: [safe(x) for x in v[:20]] for g, v in protected.changed(loop._pinned, now).items()
                },
                "old_snapshot_digest": digest_json(loop._base_snap),
                "new_snapshot_digest": digest_json(snapshot),
                "rebaselined_paths": [safe(x) for x in moved[:50]],
            }
        else:
            completing = view.resume_to == "diff_checks" and loop._completed_with_own_evidence(view)
            if loop._protected_diff(now, completing=completing):
                raise LoopError(
                    f"{view.loop_id}: protected files differ from the pinned versions; restore them, "
                    "or review the change and pass --rebaseline"
                )
            if view.reason == "new_acceptance_tests":
                new = protected.new_acceptance(loop._pinned, now, loop._acc)
                acc = {
                    **loop._pinned.get(protected.ACCEPTANCE, {}),
                    **{x: now[protected.ACCEPTANCE][x] for x in new},
                }
                pinned = {**loop._pinned, protected.ACCEPTANCE: acc}
                reset = {"accepted_tests": [safe(x) for x in new]}
        if pinned is not None:
            ref, digest = loop._write_checkpoint(
                view.loop_id,
                f"baseline-s{view.seq}.json",
                {"snapshot": snapshot, "protected": pinned, "forbidden": loop._forbidden},
            )
            view = store.append(
                loop.led,
                view,
                "baseline_reset",
                who,
                detail={
                    "baseline_ref": ref,
                    "baseline_digest": digest,
                    "old_baseline_digest": view.baseline.get("baseline_digest"),
                    "protected": protected.group_digests(pinned),
                    "by": person.role.value,
                    **reset,
                },
            )
        view = store.append(loop.led, view, "human_resume", who, detail=detail)
        target = view.resume_to or "fixing"
        return store.append(
            loop.led, view, "transition", who, to_state=target, detail={"by": person.role.value}
        )


def abandon(
    root: Path,
    task_id: str,
    *,
    reason: str,
    token: str | Callable[[], str] | None = None,
    actor: str | None = None,
    role: str | None = None,
) -> LoopView:
    """A person ends a loop that waits for a human (authenticated as in `human_resume`)."""
    person = _authorize_person(
        root,
        task_id,
        HumanOperation.loop_abandon,
        token=token,
        reason=reason,
        actor=actor,
        role=role,
    )
    with DevLoop(root, task_id) as loop:
        view = store.active(loop.led, task_id)
        if view is None or view.state != "waiting_human":
            raise LoopError(f"{task_id}: only a loop waiting for a human can be abandoned")
        return store.append(
            loop.led,
            view,
            "transition",
            f"human:{safe(person.actor_id, 80)}",
            to_state="abandoned",
            detail={"by": person.role.value, "reason": plain(reason, 300)},
        )


def status(root: Path, task_id: str) -> DevLoopResult | None:
    with DevLoop(root, task_id) as loop:
        view = store.latest(loop.led, task_id)
        return None if view is None else loop.result(view)


# ---------------------------------------------------------------------------- CLI


def _line(res: DevLoopResult) -> str:
    usd = res.usage.get(USD, 0.0)
    wall = res.usage.get("wall_seconds", 0.0)
    head = f"{res.task}: {res.state}" + (f" ({res.reason})" if res.reason else "")
    if res.loop_id:
        head += (
            f"; loop {res.loop_id}, attempts {res.attempts}, fixes {res.fixes_used}, "
            f"{usd:.4f} USD estimated, {wall:.1f} s"
        )
    return head


class _Parser(argparse.ArgumentParser):
    """argparse repeats the offending values in its messages: a token pasted anywhere is blanked."""

    def error(self, message: str) -> NoReturn:
        super().error(TOKEN_LIKE.sub("[REDACTED]", message))


def _role_name(value: str) -> str:
    if value not in {x.value for x in Role}:
        raise argparse.ArgumentTypeError("not a role (see --help)")  # without the value
    return value


def _parser() -> argparse.ArgumentParser:
    ap = _Parser(prog="factory loop", description="bounded Claude development loop (H04)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run or resume the task's loop")
    r.add_argument("task")
    r.add_argument("--claude", default="claude", help="Claude CLI executable")
    r.add_argument(
        "--agent",
        choices=("claude", "codex", "opencode"),
        default="claude",
        help="the coding agent (another than claude needs --isolation worktree and a T2-capable adapter)",
    )
    r.add_argument("--isolation", choices=("none", "worktree"), default="none")
    r.add_argument("--json", action="store_true")
    s = sub.add_parser("status", help="show the task's latest loop")
    s.add_argument("task")
    s.add_argument("--json", action="store_true")
    for name in ("human-resume", "abandon"):
        h = sub.add_parser(name, help="a person's decision (operator token; refused in an agent session)")
        h.add_argument("task")
        h.add_argument("--actor", help="optional; must equal the authenticated actor")
        h.add_argument(
            "--role",
            type=_role_name,
            metavar="ROLE",
            help=f"optional; must equal the actor's role ({', '.join(x.value for x in Role)})",
        )
        h.add_argument("--reason", required=True)
        if name == "human-resume":
            h.add_argument("--rebaseline", action="store_true", help="pin the reviewed protected versions")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if not TASK_ID.match(args.task):  # not repeated: it may be a token pasted in the wrong place
        print("invalid task id (a capital letter and two digits, e.g. T01)", file=sys.stderr)
        return 64
    try:
        root = find_project_root()
    except ProjectRootError as exc:
        print(f"project boundary error: {exc}", file=sys.stderr)
        return 3
    if not (root / "tasks" / f"{args.task}.yaml").is_file():
        print(f"{args.task}: no task definition at tasks/{args.task}.yaml", file=sys.stderr)
        return 64
    if args.cmd == "run":
        res = run_loop(
            root, args.task, LoopConfig(claude=args.claude, agent=args.agent, isolation=args.isolation)
        )
        print(res.model_dump_json(indent=2) if args.json else _line(res))
        if not args.json:
            if res.report:
                print(f"result: {res.report}")
            for p in res.detail.get("problems", []):
                print(f"  {p}")
            if res.state == "waiting_human":
                print(
                    "  a human decides next: python -m mlops_factory.loops.dev human-resume "
                    f"{args.task} --reason <why> (or abandon), with the person's operator token"
                )
            elif res.state == "stopped":
                print(
                    "  stopped by the kill switch; state kept. Clear it (`factory resume`), then run again."
                )
        return res.exit_code
    if args.cmd == "status":
        st = status(root, args.task)
        if st is None:
            print(f"{args.task}: no loop")
            return 1
        print(st.model_dump_json(indent=2) if args.json else _line(st))
        return 0
    try:
        if args.cmd == "human-resume":
            view = human_resume(
                root,
                args.task,
                token=read_operator_token,
                actor=args.actor,
                role=args.role,
                reason=args.reason,
                rebaseline=args.rebaseline,
            )
        else:
            view = abandon(
                root,
                args.task,
                token=read_operator_token,
                actor=args.actor,
                role=args.role,
                reason=args.reason,
            )
    except LoopError as exc:
        print(str(exc), file=sys.stderr)
        # 64 when no token could be given (no terminal), as for the other operator-token commands
        return exc.__cause__.exit_code if isinstance(exc.__cause__, OperationRefused) else 1
    print(f"{args.task}: {view.loop_id} is now {view.state}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
