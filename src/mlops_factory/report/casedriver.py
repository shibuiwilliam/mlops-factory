"""Per-case end-to-end driver: setup -> doctor -> fetch -> check -> demo -> acceptance (Q04).

State lives in the SQLite control ledger, not in this process (CLAUDE.md §3): each attempt of a step is a
ledger job (`report.case_step`, `planned -> reserved -> running -> succeeded | failed | cancelled | lost`,
with pid, exit code and a result of exit code, duration, peak RSS and the SHA-256 of the step's output),
and the human gate is the ledger's append-only event log (`case_step` events `waiting_human` and
`approved`). No new table is needed. Consequences, all checked by tests:

- a step that is `done` (one succeeded attempt) is never run again, whatever happens afterwards;
- a run killed in the middle leaves its job `running` with a dead pid; the next run marks it `lost`
  (interrupted) and runs the step again from there, the steps before it untouched;
- a step that needs a person (the runner reports `waiting_human`, e.g. `make demo` without a release
  permit, or the step is gated by `approval_before`) stops the run in `waiting_human`; the run does not
  go on until a human has recorded `approved` after that wait, then the same step runs again as the next
  attempt. `approve` refuses the `agent` and `service` roles. The approval here only lets the driver
  proceed: it is not a release permit (G03), which the demo itself requires before it deploys;
- a failed step stops the run; it is retried only on request and at most `MAX_ATTEMPTS` times in total
  (an interrupted attempt counts), so a failure is never retried without end;
- the kill switch stops the run before the next step starts.

The steps are run by an injectable runner (`StepRunner`), so tests use fast fakes. `CommandRunner` runs
the real commands (`make ...`) as child processes and reads their peak RSS from `wait4`.

`acceptance` is a person's operation (G05): the command itself authenticates the person's operator token. The
runner hands `FACTORY_OPERATOR_TOKEN` only to that step, and every child keeps the agent session markers of
this process even when the given environment was filtered. Before the driver submits the step's job it asks
the runner (`precondition`): inside an agent session, without a token or with a token that would be refused,
nothing is started. The run reports `waiting_human` with the reason and records a `not_started` event: no job,
no attempt used and no approval needed, so such calls never block the step.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import signal
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import psutil

from mlops_factory.approval.tokens import TOKEN_ENV, HumanOperation, OperationRefused, check_human
from mlops_factory.canonical import digest_bytes
from mlops_factory.caseids import ACTIVE_CASES as CASES
from mlops_factory.contracts.base import Role
from mlops_factory.control.budget import Budget
from mlops_factory.control.ledger import Job, Ledger, LedgerError
from mlops_factory.loops.refusals import agent_session_env, agent_session_marker
from mlops_factory.paths import FactoryPaths

STEPS: tuple[str, ...] = ("setup", "doctor", "fetch", "check", "demo", "acceptance")
OPERATION = "report.case_step"
ENTITY = "case_step"
MAX_ATTEMPTS = 3
EXIT_WAITING_HUMAN = 75
EXIT_STOPPED = 77
_IDENT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-]{0,63}$")  # `_`: the case ids are `<case>_demo` (V16)

StepState = Literal["done", "pending", "failed", "interrupted", "waiting_human", "running"]
RunState = Literal["completed", "incomplete", "waiting_human", "failed", "stopped", "busy"]
EXIT_OF: dict[str, int] = {
    "completed": 0,
    "incomplete": 1,
    "failed": 1,
    "waiting_human": EXIT_WAITING_HUMAN,
    "stopped": EXIT_STOPPED,
    "busy": 73,
}


class DriverError(LedgerError):
    pass


@dataclass(frozen=True)
class StepResult:
    exit_code: int
    duration_seconds: float
    peak_rss_mib: float | None
    output_digest: str
    waiting_human: str | None = None  # a person is needed: why (the step is not done)

    def as_dict(self) -> dict[str, Any]:
        return {
            "exit_code": self.exit_code,
            "duration_seconds": round(self.duration_seconds, 3),
            "peak_rss_mib": None if self.peak_rss_mib is None else round(self.peak_rss_mib, 1),
            "output_digest": self.output_digest,
            "waiting_human": self.waiting_human,
        }


StepRunner = Callable[[str, str], StepResult]


@dataclass(frozen=True)
class StepView:
    step: str
    state: StepState
    attempts: int
    reason: str = ""
    exit_code: int | None = None
    duration_seconds: float | None = None
    peak_rss_mib: float | None = None
    output_digest: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if v not in (None, "")}


@dataclass(frozen=True)
class CaseRun:
    case: str
    profile: str
    state: RunState
    steps: tuple[StepView, ...]
    reason: str = ""
    next_action: str = ""

    @property
    def exit_code(self) -> int:
        return EXIT_OF[self.state]

    def as_dict(self) -> dict[str, Any]:
        return {
            "case": self.case,
            "profile": self.profile,
            "state": self.state,
            "reason": self.reason,
            "next_action": self.next_action,
            "steps": [s.as_dict() for s in self.steps],
        }


def _ident(value: str, what: str) -> str:
    if not _IDENT.match(value):
        raise DriverError(f"{what} {value!r} must match {_IDENT.pattern}")
    return value


def _alive(job: Job) -> bool:
    """Whether the process that was running a job is still there (and is not this process's past)."""
    if job.pid is None or job.pid == os.getpid():
        return False  # a run of this very process cannot still be inside the step it is starting again
    try:
        p = psutil.Process(job.pid)
        return job.pid_create_time is not None and abs(p.create_time() - job.pid_create_time) < 0.05
    except psutil.Error:
        return False


class CaseDriver:
    def __init__(
        self,
        ledger: Ledger,
        runner: StepRunner,
        *,
        profile: str = "lite",
        steps: Sequence[str] = STEPS,
        approval_before: Sequence[str] = (),
        budget: Budget | None = None,
        actor: str = "case-driver",
        label: str = "final",
    ) -> None:
        unknown = [s for s in approval_before if s not in steps]
        if unknown:
            raise DriverError(f"approval_before names steps that are not run: {unknown}")
        self.ledger, self.runner = ledger, runner
        self.profile = _ident(profile, "profile")
        self.steps = tuple(steps)
        self.approval_before = frozenset(approval_before)
        self.budget = budget or Budget(ledger)
        self.actor = actor
        self.label = _ident(label, "label")

    # ------------------------------------------------------------------ naming and reading state

    def _entity(self, case: str, step: str) -> str:
        return f"{self.label}:{_ident(case, 'case')}:{self.profile}:{step}"

    def _attempts(self, case: str, step: str) -> list[Job]:
        prefix = self._entity(case, step) + "#"
        rows = self.ledger.conn.execute(
            "SELECT job_id FROM jobs WHERE operation=? AND instr(idempotency_key, ?)=1", (OPERATION, prefix)
        ).fetchall()
        jobs = [self.ledger.get_job(r["job_id"]) for r in rows]
        return sorted(jobs, key=lambda j: int(j.idempotency_key.rsplit("#", 1)[1]))

    def _awaiting_approval(self, case: str, step: str) -> str | None:
        """The reason of a wait that no `approved` event has followed, else None."""
        last: dict[str, Any] | None = None
        for ev in self.ledger.events(self._entity(case, step)):
            if ev["entity"] == ENTITY and ev["kind"] in ("waiting_human", "approved"):
                last = ev
        if last is not None and last["kind"] == "waiting_human":
            return str(last["detail"].get("reason", "waiting for a human"))
        return None

    def _view(self, case: str, step: str, *, repair: bool) -> StepView:
        jobs = self._attempts(case, step)
        n = len(jobs)
        done = next((j for j in jobs if j.state == "succeeded"), None)
        if done is not None:
            return self._view_of(step, "done", n, done)
        if not jobs:
            wait = self._awaiting_approval(case, step)
            return StepView(step, "waiting_human" if wait else "pending", 0, wait or "")
        last = jobs[-1]
        if last.state in ("planned", "reserved", "running"):
            if last.state == "running" and _alive(last):
                return StepView(step, "running", n, f"attempt {n} is running in pid {last.pid}")
            if repair:
                self._mark_interrupted(last)
            return StepView(step, "interrupted", n, f"attempt {n} was interrupted before it finished")
        if last.state == "lost":
            return StepView(step, "interrupted", n, f"attempt {n} was interrupted before it finished")
        wait = self._awaiting_approval(case, step)
        if last.state == "cancelled" and last.failure_class == "waiting_human":
            return self._view_of(
                step, "waiting_human" if wait else "pending", n, last, reason=wait or "approved"
            )
        return self._view_of(step, "failed", n, last, reason=f"attempt {n} exited {last.exit_code}")

    @staticmethod
    def _view_of(step: str, state: StepState, n: int, job: Job, reason: str = "") -> StepView:
        r = job.result or {}
        return StepView(
            step,
            state,
            n,
            reason,
            job.exit_code,
            r.get("duration_seconds"),
            r.get("peak_rss_mib"),
            r.get("output_digest"),
        )

    def _mark_interrupted(self, job: Job) -> None:
        # running -> lost; a job that never started ends failed. Both are final: the retry is a new attempt.
        target = "lost" if job.state == "running" else "failed"
        self.ledger.transition(
            job.job_id,
            target,
            expected_version=job.version,
            actor=self.actor,
            reason="interrupted: the process that ran this step is gone",
            failure_class="interrupted",
        )

    def status(self, case: str) -> CaseRun:
        views = tuple(self._view(case, s, repair=False) for s in self.steps)
        return self._summarize(case, views)

    def _summarize(self, case: str, views: tuple[StepView, ...]) -> CaseRun:
        for v in views:
            if v.state == "done":
                continue
            state: RunState = "incomplete"  # pending / interrupted: not finished, nothing blocks it
            if v.state == "waiting_human":
                state = "waiting_human"
            elif v.state == "failed":
                state = "failed"
            elif v.state == "running":
                state = "busy"
            return CaseRun(
                case, self.profile, state, views, f"{v.step}: {v.reason or v.state}", self._next(case, v)
            )
        return CaseRun(case, self.profile, "completed", views)

    def _cmd(self, case: str) -> str:
        return f"factory report case --case {case} --profile {self.profile}"

    def _next(self, case: str, v: StepView) -> str:
        if v.state == "waiting_human":
            return (
                f"a human reviews and approves ({v.reason}); then record it with `{self._cmd(case)} "
                f"--approve {v.step} --by <human-id> --role <role>` and run again"
            )
        if v.state == "failed":
            return f"read the step's log, fix the cause, then `{self._cmd(case)} --retry`"
        if v.state in ("pending", "interrupted"):
            return f"run `{self._cmd(case)}` (it continues from this step)"
        return ""

    # ------------------------------------------------------------------ approval

    def approve(self, case: str, step: str, *, actor_id: str, role: str, note: str = "") -> None:
        """Record that a human has reviewed what the step waited for. Agents and services are refused."""
        if step not in self.steps:
            raise DriverError(f"unknown step {step!r}")
        try:
            r = Role(role)
        except ValueError as exc:
            raise DriverError(f"unknown role {role!r}") from exc
        if r in (Role.agent, Role.service):
            raise DriverError(f"the {role} role cannot approve: a person must (self-approval is refused)")
        if not actor_id.strip():
            raise DriverError("approval needs the id of the person")
        if self._awaiting_approval(case, step) is None:
            raise DriverError(f"{case}/{step} is not waiting for an approval")
        self.ledger.record(
            ENTITY, self._entity(case, step), "approved", actor_id, role=role, note=note[:200], step=step
        )

    # ------------------------------------------------------------------ running

    def run(self, case: str, *, retry_failed: bool = False) -> CaseRun:
        """Run the case from its first unfinished step, stopping where a person or a failure stops it."""
        _ident(case, "case")
        for step in self.steps:
            v = self._view(case, step, repair=True)
            if v.state == "done":
                continue
            if self.budget.stopped():
                return self._stopped(case, "kill switch is set")
            if v.state == "running":
                return self._finish(case, step, "busy", v.reason)
            if v.state == "waiting_human":
                return self._finish(case, step, "waiting_human", v.reason)
            if v.state == "failed" and not retry_failed:
                return self._finish(case, step, "failed", v.reason + "; not retried without --retry")
            if v.attempts >= MAX_ATTEMPTS:
                return self._finish(case, step, "failed", f"{v.attempts} attempts used (cap {MAX_ATTEMPTS})")
            if step in self.approval_before and v.attempts == 0 and self._first_gate(case, step):
                return self._finish(case, step, "waiting_human", "approval required before this step")
            precondition = getattr(self.runner, "precondition", None)
            if precondition is not None and (why := precondition(case, step)) is not None:
                return self._not_started(case, step, why)
            outcome = self._attempt(case, step, v.attempts + 1)
            if outcome != "succeeded":
                return self._finish(
                    case, step, "waiting_human" if outcome == "waiting_human" else "failed", ""
                )
        return self.status(case)

    def _not_started(self, case: str, step: str, why: str) -> CaseRun:
        """A step whose precondition does not hold: nothing is submitted or run, and no attempt is used."""
        self.ledger.record(
            ENTITY, self._entity(case, step), "not_started", self.actor, reason=why[:300], step=step
        )
        views = tuple(self._view(case, s, repair=False) for s in self.steps)
        todo = (
            f"a person runs `{self._cmd(case)}` with the step's inputs and {TOKEN_ENV} set, outside an agent "
            "session (nothing was started and no attempt was used)"
        )
        return CaseRun(case, self.profile, "waiting_human", views, f"{step}: {why}", todo)

    def _first_gate(self, case: str, step: str) -> bool:
        """True while the gate before `step` has no approval (records the wait once)."""
        if self._has_event(case, step, "approved"):
            return False
        if self._awaiting_approval(case, step) is None:
            self.ledger.record(
                ENTITY,
                self._entity(case, step),
                "waiting_human",
                self.actor,
                reason="approval required before this step",
                step=step,
            )
        return True

    def _has_event(self, case: str, step: str, kind: str) -> bool:
        return any(
            e["entity"] == ENTITY and e["kind"] == kind for e in self.ledger.events(self._entity(case, step))
        )

    def _stopped(self, case: str, reason: str) -> CaseRun:
        views = tuple(self._view(case, s, repair=False) for s in self.steps)
        return CaseRun(
            case, self.profile, "stopped", views, reason, "factory resume (operator), then run again"
        )

    def _finish(self, case: str, step: str, state: RunState, reason: str) -> CaseRun:
        views = tuple(self._view(case, s, repair=False) for s in self.steps)
        view = next(v for v in views if v.step == step)
        why = f"{step}: {reason or view.reason}"
        return CaseRun(case, self.profile, state, views, why, self._next(case, view))

    def _attempt(self, case: str, step: str, n: int) -> str:
        key = f"{self._entity(case, step)}#{n}"
        job, _ = self.ledger.submit_job(
            OPERATION,
            key,
            {"label": self.label, "case": case, "profile": self.profile, "step": step, "attempt": n},
            actor=self.actor,
            case_id=case if case in CASES else None,
        )
        job = self.ledger.transition(job.job_id, "reserved", expected_version=job.version, actor=self.actor)
        me = psutil.Process()
        job = self.ledger.transition(
            job.job_id,
            "running",
            expected_version=job.version,
            actor=self.actor,
            pid=me.pid,
            pid_create_time=me.create_time(),
            job_token="driver-" + uuid.uuid4().hex[:12],
        )
        try:
            res = self.runner(case, step)
        except Exception as exc:  # noqa: BLE001  the runner's own failure: a failed attempt, recorded without any payload
            self.ledger.transition(
                job.job_id,
                "failed",
                expected_version=job.version,
                actor=self.actor,
                reason=f"runner error: {type(exc).__name__}",
                exit_code=-1,
                failure_class="runner_error",
                result_json={"error": f"{type(exc).__name__}: {str(exc)[:160]}"},
            )
            return "failed"
        except BaseException:
            # Ctrl-C / SystemExit: leave a lost (interrupted) attempt, never a running one
            self.ledger.transition(
                job.job_id,
                "lost",
                expected_version=job.version,
                actor=self.actor,
                reason="interrupted",
                failure_class="interrupted",
            )
            raise
        if res.waiting_human:
            self.ledger.transition(
                job.job_id,
                "cancelled",
                expected_version=job.version,
                actor=self.actor,
                reason="waiting for a human",
                exit_code=res.exit_code,
                failure_class="waiting_human",
                result_json=res.as_dict(),
            )
            self.ledger.record(
                ENTITY,
                self._entity(case, step),
                "waiting_human",
                self.actor,
                reason=res.waiting_human[:300],
                step=step,
                attempt=n,
            )
            return "waiting_human"
        ok = res.exit_code == 0
        self.ledger.transition(
            job.job_id,
            "succeeded" if ok else "failed",
            expected_version=job.version,
            actor=self.actor,
            exit_code=res.exit_code,
            failure_class=None if ok else "nonzero_exit",
            result_json=res.as_dict(),
        )
        return "succeeded" if ok else "failed"


def status_only(case: str, step: str) -> StepResult:
    """A runner for read-only use of the driver (`status`): running with it is a programming error."""
    raise DriverError("this driver is read-only; it has no runner")


# ----------------------------------------------------------------------------- real commands

CommandBuilder = Callable[[str], list[str] | None]


def default_commands(
    profile: str = "lite",
    *,
    candidate: str | None = None,
    request_id: str | None = None,
    baseline: str | None = None,
    make: str = "make",
) -> dict[str, CommandBuilder]:
    """The Makefile entry points of CLAUDE.md §4, per case. `acceptance` needs the frozen candidate."""

    def simple(*argv: str) -> CommandBuilder:
        return lambda case: [make, *argv, f"PROFILE={profile}", f"CASE={case}"]

    def acceptance(case: str) -> list[str] | None:
        if not candidate or not request_id:
            return None  # which candidate to evaluate is a decision, not something to guess
        argv = [make, "acceptance", f"CASE={case}", f"CANDIDATE={candidate}", f"REQUEST={request_id}"]
        return argv + ([f"BASELINE={baseline}"] if baseline else [])

    return {
        "setup": simple("setup"),
        "doctor": simple("doctor"),
        "fetch": simple("fetch"),
        "check": simple("check"),
        "demo": simple("demo"),
        "acceptance": acceptance,
    }


@dataclass
class CommandRunner:
    """Runs a step's command as a child process in its own process group.

    Records the exit code, wall time, the child's peak RSS (`wait4`) and the SHA-256 of its combined
    output, which is written to `log_dir` (local, never printed). A `service` step (`make demo`) does not
    end by itself: its JSON status lines are read, `waiting_human` stops it and is reported as a wait,
    and a `running`/`deployed` line is the success (the services are then stopped with SIGINT, as `make
    stop` would; the review page is up only while the demo runs, so a person approves with
    `factory permit serve` meanwhile, see docs/user/runbooks/acceptance-walkthrough.md)."""

    root: Path
    commands: Mapping[str, CommandBuilder]
    log_dir: Path
    env: Mapping[str, str] = field(default_factory=dict)
    service_steps: frozenset[str] = frozenset({"demo"})
    human_steps: frozenset[str] = frozenset({"acceptance"})  # a person's operator token is needed (G05)
    timeout_seconds: float = 3600.0
    service_timeout_seconds: float = 900.0
    stop_grace_seconds: float = 30.0

    def _child_env(self, step: str) -> dict[str, str]:
        # a child never loses an agent session marker, even if the caller filtered the environment
        env = {**self.env, **agent_session_env()}
        if step not in self.human_steps:
            env.pop(TOKEN_ENV, None)  # the person's token goes to no other step
        return env

    def _blocked(self, step: str) -> tuple[int, str] | None:
        """(exit code, why) when a human step must not be started; nothing is run or recorded here."""
        if step not in self.human_steps:
            return None
        env = self._child_env(step)
        if (session := agent_session_marker(env)) is not None:
            return 1, f"refused inside an agent session ({session}); a person runs it"
        if not (token := env.get(TOKEN_ENV)):
            return 64, f"a person's operator token is needed ({TOKEN_ENV}); a person runs it"
        try:
            check_human(FactoryPaths(self.root), HumanOperation.acceptance, token)
        except OperationRefused as exc:
            return 1, f"the operator token is refused ({exc.code}): {exc.message}; a person runs it"
        return None

    def precondition(self, case: str, step: str) -> str | None:
        """Why the step cannot be started now, else None (asked by `CaseDriver` before it submits a job)."""
        blocked = self._blocked(step)
        return None if blocked is None else blocked[1]

    def __call__(self, case: str, step: str) -> StepResult:
        build = self.commands.get(step)
        argv = build(case) if build else None
        if argv is None:
            return StepResult(
                64, 0.0, None, digest_bytes(b""), waiting_human=f"{step}: its input is not provided"
            )
        if (blocked := self._blocked(step)) is not None:  # also when the runner is called on its own
            return StepResult(blocked[0], 0.0, None, digest_bytes(b""), waiting_human=f"{step}: {blocked[1]}")
        env = self._child_env(step)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        log = self.log_dir / f"{case}-{step}-{uuid.uuid4().hex[:8]}.log"
        service = step in self.service_steps
        t0 = time.perf_counter()
        with log.open("wb") as out:
            import subprocess

            proc = subprocess.Popen(
                argv,
                cwd=self.root,
                env=env,
                stdout=out,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            code, rss, marker, timed_out = self._wait(proc.pid, log, service)
        data = log.read_bytes()
        res = StepResult(124 if timed_out else code, time.perf_counter() - t0, rss, digest_bytes(data))
        if marker is not None and marker[0] == "waiting_human":
            return StepResult(code, res.duration_seconds, rss, res.output_digest, waiting_human=marker[1])
        if marker is not None and marker[0] == "ready":
            return StepResult(
                0 if code in (0, EXIT_WAITING_HUMAN, -signal.SIGINT) else code,
                res.duration_seconds,
                rss,
                res.output_digest,
            )
        return res

    def _wait(
        self, pid: int, log: Path, service: bool
    ) -> tuple[int, float | None, tuple[str, str] | None, bool]:
        deadline = time.monotonic() + (self.service_timeout_seconds if service else self.timeout_seconds)
        marker: tuple[str, str] | None = None
        kill_at: float | None = None
        interrupted = False
        timed_out = False
        while True:
            done, status, ru = os.wait4(pid, os.WNOHANG)
            if done:
                code = _code(status)
                if not interrupted:
                    marker = marker or (_scan(log) if service else None)
                return code, _rss_mib(ru.ru_maxrss), marker, timed_out
            now = time.monotonic()
            if service and marker is None:
                marker = _scan(log)
            if (marker is not None or now > deadline) and not interrupted:
                interrupted = True
                timed_out = marker is None
                _signal_group(pid, signal.SIGINT)  # what `make stop` / Ctrl-C does: a clean stop
                kill_at = now + self.stop_grace_seconds
            if kill_at is not None and now > kill_at:
                _signal_group(pid, signal.SIGKILL)
                kill_at = None
            time.sleep(0.05)


def _signal_group(pid: int, sig: int) -> None:
    with contextlib.suppress(ProcessLookupError):
        os.killpg(pid, sig)


def _code(status: int) -> int:
    return os.waitstatus_to_exitcode(status)


def _rss_mib(maxrss: int) -> float:
    # macOS reports bytes, Linux kilobytes
    import sys

    return maxrss / (1024 * 1024) if sys.platform == "darwin" else maxrss / 1024


def _scan(log: Path) -> tuple[str, str] | None:
    """The first JSON status line of a service step: `waiting_human` or deployed `running`."""
    try:
        text = log.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    for line in text.splitlines():
        if not line.startswith("{"):
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if not isinstance(rec, dict):
            continue
        if rec.get("state") == "waiting_human":
            return "waiting_human", "; ".join(str(r) for r in rec.get("reasons") or ["no servable release"])[
                :300
            ]
        if rec.get("state") == "running" and rec.get("deployed") is True:
            return "ready", "services are up"
    return None


# ----------------------------------------------------------------------------- offline replay

CLAUDE_ENV_PREFIXES = ("ANTHROPIC_", "CLAUDE")


def offline_env(
    base: Mapping[str, str] | None = None, *, claude_names: Sequence[str] = ("claude",)
) -> dict[str, str]:
    """A child environment in which the Claude CLI cannot be found and the network is declared off.

    PATH loses every directory that holds one of `claude_names`; Anthropic/Claude variables are dropped;
    `FACTORY_NO_NETWORK` and `HF_HUB_OFFLINE` are set so the offline cache is all that is read."""
    src = dict(os.environ if base is None else base)
    keep = ("PATH", "HOME", "TMPDIR", "LANG", "LC_ALL", "TERM", "UV_CACHE_DIR", "FACTORY_PROJECT_ROOT")
    env = {k: src[k] for k in keep if k in src}
    dirs = [d for d in env.get("PATH", "").split(os.pathsep) if d]
    env["PATH"] = os.pathsep.join(d for d in dirs if not any((Path(d) / n).exists() for n in claude_names))
    env.update({"FACTORY_NO_NETWORK": "1", "HF_HUB_OFFLINE": "1", "PYTHONHASHSEED": "0"})
    return env


def claude_visible(env: Mapping[str, str], claude_names: Sequence[str] = ("claude",)) -> bool:
    import shutil

    return any(shutil.which(n, path=env.get("PATH", "")) for n in claude_names)


def replay_commands(profile: str = "lite", *, python: str | None = None) -> dict[str, CommandBuilder]:
    """smoke/demo through the project's own entry point (no `make`, no `uv`: nothing that could install)."""
    import sys

    py = python or sys.executable

    def entry(sub: str) -> CommandBuilder:
        return lambda case: [py, "-m", "mlops_factory.cli.main", sub, "--case", case, "--profile", profile]

    return {"smoke": entry("smoke"), "demo": entry("demo")}


def offline_replay(
    ledger: Ledger,
    root: Path,
    case: str,
    *,
    profile: str = "lite",
    steps: Sequence[str] = ("smoke",),
    log_dir: Path | None = None,
    env: Mapping[str, str] | None = None,
    python: str | None = None,
) -> CaseRun:
    """Re-run the smoke (and optionally demo) path from the offline cache with no Claude CLI visible.

    Refuses to start if the child environment could still reach `claude`. The result is recorded in the
    ledger like any case run (label `replay`), so the report can show it."""
    child_env = dict(env) if env is not None else offline_env()
    if claude_visible(child_env):
        raise DriverError("the Claude CLI is visible in the replay environment; refusing to start")
    runner = CommandRunner(
        root,
        replay_commands(profile, python=python),
        log_dir or root / ".factory" / "reports" / "case-runs" / "replay",
        env=child_env,
    )
    return CaseDriver(ledger, runner, profile=profile, steps=steps, label="replay").run(case)
