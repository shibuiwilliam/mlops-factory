"""The bounded experiment controller (L01): one improvement request, one state machine, state in the ledger.

    observing  : build the workspace (once), run the incumbent's params through DVC (trial 0) and
                 measure its dev primary metric from the stored predictions
    proposing  : apply the stop rules; replay a stored proposal, or ask the proposer and store its answer
    checking   : validate the hypothesis, compare the proposer's claims with the stored decisions,
                 check the change scope (`scope.check`), refuse duplicates, reserve the trial budget
    running    : render the incumbent's params + the overrides in the workspace and run `dvc repro`
                 (bounded by its wall and CPU holds and the kill switch); a transient failure is
                 retried as a new attempt of the same trial (at most `transient_retries`)
    comparing  : recompute the dev metric of the trial and of the incumbent from the stored
                 predictions with CIs; adopt the trial as the new incumbent or keep the incumbent
    frozen | kept | halted : final (request -> Frozen or Stopped)
    stopped    : the kill switch; the next run after it is cleared resumes the recorded state

Stop rules are evaluated by the controller before every proposal, never by asking a model:
`stagnation_limit` (contract, default 3) consecutive trials without adoption; the trial cap (the
contract's `max_trials_per_request` and the policy profile's `trials`, lowered by `max_trials`);
wall time, CPU time and estimated LLM cost of the request scope `request:<id>` (W03 reservations;
a denied reservation, or a usage over a limit, stops the loop); `max_refusals_in_row` refused
proposals in a row; the acceptance-submission caps of the G02 intake (checked at the start and
before freezing; the intake rules are unchanged); the kill switch (checked before every step and
polled while DVC or Claude runs); a change of the contracts, the budget policy, the dev split,
`uv.lock` or the executed code pinned at creation (`protected_changed`); a proposer stop.

Robustness: every step is restartable from the ledger (each event is written after the effect it
records, and each budget reservation is looked up by its idempotency key before a new one is
computed); an exception inside a step ends the loop as `halted` (`step_error`, the traceback in the
loop's `errors.log`), never as an open loop that fails on every resume. Ending a loop settles or
releases every hold it still has (a hold of work that started is charged in full, one that never
started is released) and marks an admitted trial that never ran as `not_run`. A broken hash chain
of the ledger refuses the run before anything is written.

Search loops (N02, `ExperimentConfig.tuning`; `loops.experiment.searching`, ADR-0069): the proposer names
search RANGES inside TUNABLES and an expectation instead of a point. `checking` admits them (`scope.check`,
before any budget is reserved: `range_admitted`) and `proposing` then draws one point at a time from an
Optuna study (a `proposal` with `source: optuna`), up to `trials_per_range` per admitted range. Each point
is an ordinary one-point hypothesis: the same scope check, budget reservation, pipeline-workflow trial,
paired-delta comparison with the incumbent and verdict as a proposed point. The study never decides to
stop (every stop rule above is unchanged); it only ever agrees with the trial cap. Its record of each
trial (complete / failed / cancelled, the dev value recomputed by the evaluator) is written to the ledger
as a typed `tuning_trial` event, after the trial's own events, and a study left behind by a crash is
reconciled from the ledger on resume (`_sync_study`). The loop still ends at freezing ONE candidate;
nothing here evaluates acceptance data or submits to the acceptance intake.

A run ends with a final state when nothing improved over the start (`kept`: the incumbent is kept,
a normal outcome), when the best trial is better than the start on dev and an acceptance slot is
left (`frozen`: the candidate spec `factory.experiment.frozen/v1`, with the source snapshot and the
executed code digest), or when the loop cannot continue (`halted`). Building the candidate bundle
(R02 `freeze`) and submitting it (G02) are separate operations.

Resume: a new process takes over the lease of a dead holder, records `resumed`, stops the orphaned
DVC session or Claude child recorded in the ledger (pid + start time), charges their holds in full,
and continues: a stored answer or proposal is replayed (never regenerated); a lost trial attempt is
a transient failure of that trial (a new attempt, within the retry limit), never a new trial; an
admitted trial that never started runs with its reservation.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import shutil
import threading
import time
import traceback
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, NoReturn, Protocol

import yaml
from pydantic import ValidationError

from mlops_factory.canonical import canonical_bytes, digest_bytes, digest_file, digest_json
from mlops_factory.contracts.contracts import DataContract, EvaluationContract, ExperimentContract
from mlops_factory.contracts.registry import DocumentError, load_document
from mlops_factory.control.budget import Budget, BudgetDenied, load_budget_policy
from mlops_factory.control.crash import crash_point
from mlops_factory.control.ledger import IllegalTransition, Ledger, LedgerError, StaleVersion
from mlops_factory.loops.experiment import devcompare, scope, store, workspace
from mlops_factory.loops.experiment.hypothesis import ExperimentHypothesis
from mlops_factory.loops.experiment.proposers import (
    PROMPT_VERSION,
    PROMPT_VERSION_SEARCH,
    Answer,
    ClaudeProposer,
    DeterministicProposer,
    ProposerContext,
)
from mlops_factory.loops.experiment.store import ExpView, LoopBusy, LoopError, StaleLoop, Trial
from mlops_factory.orchestration import tuning as trial_link
from mlops_factory.paths import FactoryPaths

Profile = Literal["lite", "standard", "extended"]
USD, WALL, CPU, TRIALS = "llm_usd_estimated", "wall_seconds", "cpu_seconds", "trials"
UNAVAILABLE = ("cli_missing", "cli_incompatible")
EXIT = {"frozen": 0, "kept": 0, "halted": 1, "stopped": 75, "busy": 75, "refused": 64}
TEST_HOOKS_ENV = "FACTORY_EXPERIMENT_TEST_HOOKS"
"""`code_root` is accepted only while this variable is `1` (tests); a loop that ran it is never frozen."""
GIB = 1024**3


class StartRefused(RuntimeError):
    def __init__(self, reason: str, detail: str) -> None:
        super().__init__(f"{reason}: {detail}")
        self.reason, self.detail = reason, detail


@dataclass(frozen=True)
class ExperimentConfig:
    case: str
    request: str
    profile: Profile = "lite"
    model: str | None = None  # default: the contract's comparison model
    actor: str = "experiment-loop"
    max_trials: int | None = None  # can only lower the contract / policy cap
    transient_retries: int = 2
    max_refusals_in_row: int = 3
    min_trial_seconds: float = 10.0
    claude_timeout_seconds: float = 300.0
    claude_call_usd: float = 0.5
    min_call_usd: float = 0.01
    poll_seconds: float = 0.25
    kill_grace_seconds: float = 3.0
    bootstrap_seed: int = 0
    code_root: Path | None = None
    """Test hook (needs `FACTORY_EXPERIMENT_TEST_HOOKS=1`): a package tree that stands in for the
    installed `mlops_factory` (what trials run and what is pinned). Recorded; such a loop never freezes."""
    storage_cap_bytes: int | None = None
    """Can only lower the profile's `.factory` storage cap (docs/design/02-mac-runtime.md)."""
    tuning: bool = False
    """A search loop (N02): hypotheses propose ranges inside TUNABLES and an Optuna study picks the points.
    Recorded at creation; a resumed loop keeps the mode it was created with."""
    trials_per_range: int = 3
    """Points drawn from one admitted range before the proposer is asked again (search loops)."""
    rss_limit_bytes: int | None = None
    """Search loops: can only lower the profile's Factory RSS target, the limit on the resident memory of a
    trial's whole process session (`workspace.bounded`)."""


class TrialRunner(Protocol):
    def __call__(
        self,
        ws: Path,
        case: str,
        *,
        log: Path,
        timeout: float,
        cpu_limit: float | None,
        should_stop: Callable[[], bool],
        on_start: Callable[[int, float], None],
        on_poll: Callable[[], None] | None = None,
        poll: float = 0.25,
        grace: float = 3.0,
        rss_limit: int | None = None,
    ) -> workspace.TrialRun: ...


class _Stop(Exception):
    """Internal: the step ended the run (paused or final); carries the latest view."""

    def __init__(self, view: ExpView) -> None:
        self.view = view


def _fmt(x: Any) -> str:
    return "n/a" if x is None else f"{float(x):.6g}"


def _down(x: float, digits: int) -> float:
    """Round a hold down: a hold rounded up past what is left would be denied (W03 checks
    used + hold <= limit), stopping the loop on a fraction of a millisecond."""
    scale = float(10**digits)
    return float(math.floor(x * scale)) / scale


class ExperimentLoop:
    def __init__(
        self,
        root: Path,
        cfg: ExperimentConfig,
        proposer: DeterministicProposer | ClaudeProposer,
        *,
        runner: TrialRunner | None = None,
    ) -> None:
        self.root = root.resolve()
        self.paths = FactoryPaths(self.root)
        self.cfg = cfg
        self.proposer = proposer
        self.runner: TrialRunner = runner or workspace.repro
        self.owner = f"{cfg.actor}:{os.getpid()}"
        self._truth: devcompare.DevTruth | None = None
        self._cap: Any = None
        self._isolated: set[str] = set()
        self._search_state: Any = None  # searching.Search, built on first use (search loops only)

    # ------------------------------------------------------------------ public

    def run(self) -> dict[str, Any]:
        with Ledger(self.paths.control_db) as led:
            self.led, self.budget = led, Budget(led)
            try:
                prev = store.acquire_lease(led, self.owner)
            except LoopBusy as exc:
                return {"state": "busy", "reason": str(exc), "exit_code": EXIT["busy"]}
            try:
                hooks = os.environ.get(TEST_HOOKS_ENV) == "1"
                if self.cfg.code_root is not None and not hooks:
                    return {
                        "state": "refused",
                        "reason": "test_hook_refused",
                        "detail": f"code_root is a test hook; it needs {TEST_HOOKS_ENV}=1",
                        "exit_code": EXIT["refused"],
                    }
                bad = led.verify_chain()
                if bad:  # nothing is written on top of a broken chain; a human must look first
                    return {
                        "state": "refused",
                        "reason": "ledger_chain_broken",
                        "detail": f"{len(bad)} event(s) do not match the hash chain",
                        "exit_code": EXIT["refused"],
                    }
                try:
                    view, resumed = self._open()
                except StartRefused as exc:
                    led.record(
                        store.ENTITY,
                        f"exploop-{self.cfg.request}"[:140],
                        "start_refused",
                        self.cfg.actor,
                        reason=exc.reason,
                        detail=exc.detail,
                    )
                    return {
                        "state": "refused",
                        "reason": exc.reason,
                        "detail": exc.detail,
                        "exit_code": EXIT["refused"],
                    }
                hooked = view.created.get("code_root") == "test_hook"
                if hooked and (not hooks or self.cfg.code_root is None):
                    return {
                        "state": "refused",
                        "reason": "test_hook_refused",
                        "detail": f"{view.loop_id} runs a test hook (code_root and {TEST_HOOKS_ENV}=1)",
                        "exit_code": EXIT["refused"],
                    }
                if resumed:
                    view = self._append(
                        view, "resumed", previous_pid=(prev or {}).get("pid"), state=view.state
                    )
                view = self._drive(view)
                return self._result(view)
            finally:
                if self._search_state is not None:
                    with contextlib.suppress(Exception):
                        self._search_state.close()
                    self._search_state = None
                with contextlib.suppress(Exception):
                    store.release_lease(led)

    # ------------------------------------------------------------------ opening

    def _contracts(self) -> tuple[ExperimentContract, EvaluationContract, DataContract]:
        base = self.root / "contracts" / "cases" / self.cfg.case
        exp = load_document(base / "experiment.yaml", expect=ExperimentContract)
        ev = load_document(base / "evaluation.yaml", expect=EvaluationContract)
        data = load_document(base / "data.yaml", expect=DataContract)
        assert isinstance(exp, ExperimentContract) and isinstance(ev, EvaluationContract)
        assert isinstance(data, DataContract)
        return exp, ev, data

    def _code_root(self) -> Path:
        return (self.cfg.code_root or workspace.package_root()).resolve()

    def _pinned_files(self, tuning: bool = False) -> dict[str, Path]:
        base = self.root / "contracts" / "cases" / self.cfg.case
        files = {
            "experiment_contract": base / "experiment.yaml",
            "evaluation_contract": base / "evaluation.yaml",
            "data_contract": base / "data.yaml",
            "budget_policy": self.root / "contracts" / "policy" / "budgets.yaml",
            "dev_split": self.paths.data / "splits" / self.cfg.case / "dev.parquet",
            "uv_lock": self.root / "uv.lock",
        }
        if tuning:  # a search loop also pins the v2 contract its study reads (the tuning section)
            files["experiment_contract_v2"] = base / "experiment.v2.yaml"
        return files

    def _pins(self, tuning: bool | None = None) -> dict[str, str | None]:
        on = self.cfg.tuning if tuning is None else tuning
        out: dict[str, str | None] = {
            k: (digest_file(p) if p.is_file() else None) for k, p in self._pinned_files(on).items()
        }
        out["in_process_code"] = workspace.in_process_digest(self._code_root(), self.cfg.case)
        return out

    def _model_key(self, exp: ExperimentContract) -> str:
        from mlops_factory.cases import case_module

        models: dict[str, str] = dict(case_module(self.cfg.case).MODELS)
        want = self.cfg.model or next(m.id for m in exp.models if m.role == "comparison")
        key = scope.model_key(models, want)
        if key is None:
            raise StartRefused("unknown_model", f"{want} is not a model of {self.cfg.case}")
        return key

    def _tuning_detail(self) -> dict[str, Any]:
        """The record a search loop keeps of how it searches (and the checks that it may): the v2 contract
        with a sound `tuning` section, the study's seed and the points per admitted range."""
        from mlops_factory.contracts.experiment_diff import tuning_problems
        from mlops_factory.loops.experiment import searching
        from mlops_factory.profiles import get_profile

        if self.cfg.trials_per_range < 1:
            raise StartRefused("tuning_config", "trials_per_range must be at least 1")
        path = searching.experiment_v2_path(self.root, self.cfg.case)
        try:
            v2 = searching.load_experiment_v2(self.root, self.cfg.case)
        except (DocumentError, OSError) as exc:
            raise StartRefused("tuning_contract", f"{path.name} is missing or invalid: {exc}") from None
        _exp, ev, _data = self._contracts()
        problems = tuning_problems(v2, ev)
        if problems:
            raise StartRefused("tuning_contract", "; ".join(problems))
        prof = get_profile(self.cfg.profile)
        cap = min(prof.max_trials_per_request, v2.budgets[self.cfg.profile].max_trials_per_request)
        return {
            "enabled": True,
            "sampler": v2.tuning.sampler,
            "seed": v2.seeds[0],
            "pruner": v2.tuning.pruner,
            "parallelism": v2.tuning.parallelism,
            "trials_per_range": self.cfg.trials_per_range,
            "study_cap": cap,
            "experiment_contract_v2": digest_file(path),
            "objective": "dev primary metric recomputed by the evaluator from stored dev predictions",
            "dev_values_are_optimistic_after_selection": True,
        }

    def _profile(self, view: ExpView | None = None) -> str:
        """The profile the loop was CREATED under: a resumed loop keeps its caps and limits, whatever profile
        the resuming command names."""
        return str((view.created.get("profile") if view is not None else None) or self.cfg.profile)

    @staticmethod
    def _tuning_on(view: ExpView) -> bool:
        return bool((view.created.get("tuning") or {}).get("enabled"))

    def _search(self, view: ExpView) -> Any:
        """The search loop's studies and contracts (built once per run)."""
        from mlops_factory.cases import case_module
        from mlops_factory.loops.experiment import searching

        if self._search_state is None:
            _exp, ev, data = self._contracts()
            self._search_state = searching.Search(
                root=self.root,
                case=self.cfg.case,
                model=str(view.created["model"]),
                profile=self._profile(view),
                request=self.cfg.request,
                experiment=searching.load_experiment_v2(self.root, self.cfg.case),
                evaluation=ev,
                data=data,
                models=dict(case_module(self.cfg.case).MODELS),
                acceptance=searching.acceptance_digests(self.root, list(self._base(view).get("assets", []))),
            )
        return self._search_state

    def _base_params(self) -> dict[str, Any]:
        from mlops_factory.pipelines import runner

        p = self.root / "pipelines" / self.cfg.case / "params.yaml"
        data = (
            yaml.safe_load(p.read_text(encoding="utf-8"))
            if p.is_file()
            else runner.case_params(self.cfg.case)
        )
        if not isinstance(data, dict):
            raise StartRefused("params_missing", f"pipelines/{self.cfg.case}/params.yaml is not a mapping")
        return data

    def _limits(self, exp: ExperimentContract) -> dict[str, float]:
        pol = load_budget_policy(self.root)
        eb = exp.budgets[self.cfg.profile]
        prof = pol["profiles"][self.cfg.profile]
        trials = min(eb.max_trials_per_request, int(prof["trials"]))
        if self.cfg.max_trials is not None:
            trials = min(trials, int(self.cfg.max_trials))
        return {
            TRIALS: float(trials),
            WALL: min(eb.max_request_minutes * 60.0, float(prof["wall_seconds"])),
            CPU: min(eb.max_cpu_hours * 3600.0, float(prof["cpu_seconds"])),
            USD: float(eb.max_llm_usd_estimated),
        }

    def _install_limits(self, computed: dict[str, float]) -> dict[str, Any]:
        """Set `request:<id>` once; later loops of the request only ever lower it (history kept)."""
        scope_name = self.request_scope
        src = f"experiment contract {self.cfg.case}/{self.cfg.profile} + contracts/policy/budgets.yaml"
        existing = self.budget.limits(scope_name)
        if existing is None:
            self.budget.set_limits(scope_name, computed, source=src)
            limits, note = computed, "set"
        else:
            limits = dict(existing)
            limits.update({k: v for k, v in computed.items() if k in limits and v < limits[k]})
            for k, v in computed.items():
                limits.setdefault(k, v)
            if limits != existing:
                self.budget.set_limits(scope_name, limits, source=src)
            note = "kept" if limits == existing else "lowered"
        if isinstance(self.proposer, ClaudeProposer) and self.budget.limits("session:claude") is None:
            pol = load_budget_policy(self.root)
            self.budget.set_limits(
                "session:claude", pol["dev_loop"]["session"], source="contracts/policy/budgets.yaml"
            )
        return {"limits": limits, "note": note}

    @property
    def request_scope(self) -> str:
        return f"request:{self.cfg.request}"

    def _ensure_request(self) -> str:
        try:
            state, _ = self.led.request_state(self.cfg.request)
        except LedgerError:
            self.led.create_request(self.cfg.request, self.cfg.case, actor=self.cfg.actor)
            return "Contracted"
        row = self.led.conn.execute(
            "SELECT case_id FROM requests WHERE request_id=?", (self.cfg.request,)
        ).fetchone()
        if row["case_id"] != self.cfg.case:
            raise StartRefused("request_mismatch", f"request {self.cfg.request} is for case {row['case_id']}")
        if state not in ("Contracted", "Exploring", "Rejected", "Inconclusive"):
            raise StartRefused("request_state", f"request {self.cfg.request} is {state}")
        return state

    def _open(self) -> tuple[ExpView, bool]:
        latest = store.latest(self.led, self.cfg.request)
        if latest is not None and latest.state not in store.FINAL:
            if latest.case != self.cfg.case:
                raise StartRefused("request_mismatch", f"the open loop {latest.loop_id} is for {latest.case}")
            return latest, True
        if self.cfg.case not in devcompare.SUPPORTED:
            raise StartRefused("case_not_supported", f"no dev comparison for {self.cfg.case} yet")
        from mlops_factory.evaluation.intake import valid_request_id
        from mlops_factory.snapshot import take_snapshot

        if not valid_request_id(self.cfg.request):
            raise StartRefused("request_id", "a request id is an Identifier (lower case, no spaces)")
        exp, ev, _data = self._contracts()
        if self.cfg.tuning and any(w in self.cfg.request.lower() for w in scope.ACCEPTANCE_WORDS):
            # the loop's own prediction paths carry the request id, and the dev-only objective refuses any
            # path that names acceptance data: such an id would fail every trial as `acceptance_access`
            raise StartRefused(
                "request_id", f"a search loop's request id must not contain {list(scope.ACCEPTANCE_WORDS)}"
            )
        tuning_detail = self._tuning_detail() if self.cfg.tuning else None
        if not (self.root / "contracts" / "policy" / "budgets.yaml").is_file():
            raise StartRefused(
                "budget_missing", "contracts/policy/budgets.yaml is missing (information missing)"
            )
        model = self._model_key(exp)
        request_state = self._ensure_request()
        base = self._base_params()
        installed = self._install_limits(self._limits(exp))
        lid = store.loop_id(self.cfg.request, len(store.loops_for(self.led, self.cfg.request)) + 1)
        ldir = workspace.loop_dir(self.paths, lid)
        ldir.mkdir(parents=True, exist_ok=True)
        params_doc = canonical_bytes(base)
        (ldir / "base_params.json").write_bytes(params_doc)
        snap = take_snapshot(self.root)
        detail = {
            "case": self.cfg.case,
            "profile": self.cfg.profile,
            "model": model,
            "proposer": self.proposer.kind,
            "prompt_version": (
                (PROMPT_VERSION_SEARCH if self.cfg.tuning else PROMPT_VERSION)
                if isinstance(self.proposer, ClaudeProposer)
                else None
            ),
            "pins": self._pins(),
            "tuning": tuning_detail,
            "source_snapshot": {"digest": snap.digest, "files": len(snap.files), "git_head": snap.git_head},
            "code_root": "test_hook" if self.cfg.code_root is not None else "installed_package",
            # the package trials run (copied into the workspace); a later freeze compares it with the
            # live tree (`workspace.code_digest(package_root())`)
            "executed_code": workspace.code_digest(self._code_root()),
            "limits": installed["limits"],
            "limits_note": installed["note"],
            "per_trial_seconds": exp.budgets[self.cfg.profile].max_trial_minutes * 60.0,
            "stagnation_limit": exp.budgets[self.cfg.profile].stagnation_limit,
            "transient_retries": self.cfg.transient_retries,
            "max_refusals_in_row": self.cfg.max_refusals_in_row,
            "base_params_digest": digest_bytes(params_doc),
            "request_state": request_state,
            "primary_metric": ev.primary_metric.name,
            "metric_direction": ev.primary_metric.direction,
            "workspace": workspace.rel(self.paths, ldir / "workspace"),
        }
        gen = int(lid.rsplit("-", 1)[1])
        view = store.create(self.led, self.cfg.request, actor=self.cfg.actor, generation=gen, detail=detail)
        return view, False

    # ------------------------------------------------------------------ ledger helpers

    def _append(self, view: ExpView, kind: str, **detail: Any) -> ExpView:
        return store.append(self.led, view, kind, self.cfg.actor, detail=detail)

    def _transition(self, view: ExpView, to: str, **detail: Any) -> ExpView:
        return store.append(self.led, view, "transition", self.cfg.actor, to_state=to, detail=detail)

    def _fresh(self, view: ExpView) -> ExpView:
        return store.fold(self.led, view.loop_id)

    def _pause(self, view: ExpView, resume_to: str, **detail: Any) -> NoReturn:
        view = self._transition(view, "stopped", reason="kill_switch", resume_to=resume_to, **detail)
        raise _Stop(view)

    def _beat(self) -> None:
        store.heartbeat(self.led, self.owner)

    def _ldir(self, view: ExpView) -> Path:
        return workspace.loop_dir(self.paths, view.loop_id)

    def _ws(self, view: ExpView) -> Path:
        return self._ldir(view) / "workspace"

    def _base(self, view: ExpView) -> dict[str, Any]:
        p = self._ldir(view) / "base_params.json"
        if not p.is_file() or digest_file(p) != view.created["base_params_digest"]:
            raise _Stop(self._halt(view, "checkpoint_tampered", what="base_params.json"))
        data: dict[str, Any] = json.loads(p.read_text(encoding="utf-8"))
        return data

    # ------------------------------------------------------------------ driving

    def _drive(self, view: ExpView) -> ExpView:
        steps = {
            "observing": self._observe,
            "proposing": self._propose,
            "checking": self._check,
            "running": self._execute,
            "comparing": self._compare,
        }
        lid = view.loop_id
        try:
            view = self._recover_calls(view)
            if not self._changed_pins(
                view
            ):  # a changed input halts first: its studies are settled by the halt
                view = self._sync_study(view)  # a crash between a trial's last event and the study's tell
            if view.state == "stopped":
                if self.budget.stopped():
                    return view
                view = self._transition(view, view.resume_to or "proposing", reason="kill_switch_cleared")
            while view.state in store.WORKING:
                view = self._guard(view)
                view = steps[view.state](view)
        except _Stop as stop:
            return stop.view
        except (StaleLoop, LoopBusy):
            raise  # another process owns the loop now: write nothing
        except Exception as exc:  # noqa: BLE001 - a step failed: end in a recorded state, not an open loop
            return self._step_error(lid, exc)
        return view

    def _step_error(self, lid: str, exc: Exception) -> ExpView:
        view = store.fold(self.led, lid)
        if view.state in store.FINAL:
            return view
        log = workspace.loop_dir(self.paths, lid) / "errors.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8") as fh:  # the traceback stays in the loop's directory
            fh.write(f"--- state {view.state} seq {view.seq}\n")
            fh.write("".join(traceback.format_exception(exc)))
        return self._halt(
            view,
            "step_error",
            error=type(exc).__name__,
            during=view.state,
            error_log=workspace.rel(self.paths, log),
        )

    def _guard(self, view: ExpView) -> ExpView:
        store.heartbeat(self.led, self.owner)
        if self.budget.stopped():
            self._pause(view, view.state)
        changed = self._changed_pins(view)
        if changed:
            raise _Stop(self._halt(view, "protected_changed", changed=changed))
        return view

    def _changed_pins(self, view: ExpView) -> list[str]:
        return sorted(
            k for k, d in self._pins(self._tuning_on(view)).items() if view.created["pins"].get(k) != d
        )

    def _halt(self, view: ExpView, reason: str, **detail: Any) -> ExpView:
        view = self._end_open_work(self._fresh(view))
        self._request_to("Stopped", f"experiment loop halted: {reason}")
        view = self._transition(
            view, "halted", reason=reason, best_trial=(view.incumbent or {}).get("trial"), **detail
        )
        self._write_report(view)
        return view

    def _end_open_work(self, view: ExpView) -> ExpView:
        """Before a final state: settle or release every hold this loop still has, and mark an
        admitted trial that will never complete. Work that started is charged in full (its usage is
        unknown); a hold whose work never started is released."""
        started: set[str] = set()
        for t in view.trials.values():
            for x in t.attempts.values():
                if "trial_started" in x and "attempt_reserved" in x:
                    started.add(x["attempt_reserved"]["reservation"])
        for call in view.calls.values():
            if "claude_started" in call:
                started |= {r["id"] for r in call["claude_started"].get("reservations", [])}
        rows = self.led.conn.execute(
            "SELECT reservation_id, idempotency_key, amounts_json FROM reservations WHERE state='reserved'"
        ).fetchall()
        for r in rows:
            if not str(r["idempotency_key"]).startswith(f"{view.loop_id}:"):
                continue
            if r["reservation_id"] in started:
                self.budget.settle(r["reservation_id"], json.loads(r["amounts_json"]), actor=self.cfg.actor)
            else:
                self.budget.release(
                    r["reservation_id"], actor=self.cfg.actor, reason="the loop ended before it ran"
                )
        open_trial = view.current_trial
        if open_trial is not None and open_trial.n >= 1:
            t = open_trial
            ran = any("trial_result" in x for x in t.attempts.values())
            view = self._append(
                view,
                "trial_failed",
                trial=t.n,
                failure_class="abandoned" if ran else "not_run",
                attempts=t.attempt,
                retries_exhausted=False,
            )
        try:
            return self._sync_study(view, final=True)
        except (_Stop, StaleLoop, LoopBusy):
            raise
        except Exception as exc:  # noqa: BLE001 - the loop ends anyway; the failure is recorded, never silent
            return self._append(self._fresh(view), "tuning_sync_failed", error=type(exc).__name__)

    def _request_to(self, state: str, reason: str) -> None:
        """Move the W01 improvement request (Frozen needs Exploring first; races are retried)."""
        for _ in range(4):
            try:
                cur, version = self.led.request_state(self.cfg.request)
            except LedgerError:
                return
            if cur == state:
                return
            target = (
                "Exploring"
                if state == "Frozen" and cur in ("Contracted", "Rejected", "Inconclusive")
                else state
            )
            try:
                self.led.transition_request(
                    self.cfg.request, target, expected_version=version, actor=self.cfg.actor, reason=reason
                )
            except IllegalTransition:
                return
            except StaleVersion:
                continue
            if target == state:
                return

    # ------------------------------------------------------------------ budget

    def _remaining(self) -> dict[str, float]:
        limits = self.budget.limits(self.request_scope) or {}
        used, _unknown = self.budget.usage(self.request_scope)
        out = {k: max(0.0, v - used.get(k, 0.0)) for k, v in limits.items()}
        if USD in out and self.budget.limits("session:claude") is not None:
            s_lim = self.budget.limits("session:claude") or {}
            s_used, _ = self.budget.usage("session:claude")
            out[USD] = min(out[USD], max(0.0, s_lim.get(USD, 0.0) - s_used.get(USD, 0.0)))
        return out

    def _over_limit(self) -> dict[str, float]:
        """Dimensions whose committed usage is above the request's limit (a settled run that used
        more than its hold): recorded and stopping, never silent."""
        limits = self.budget.limits(self.request_scope) or {}
        used, _ = self.budget.usage(self.request_scope)
        return {
            d: round(used.get(d, 0.0) - limits[d], 6)
            for d in (WALL, CPU, USD)
            if d in limits and used.get(d, 0.0) > limits[d] + 1e-9
        }

    def _denied_dim(self, exc: BudgetDenied) -> str:
        text = str(exc)
        if "unknown" in text:
            return "cost_unknown"
        if "kill switch" in text:
            return "kill_switch"
        for dim in (TRIALS, WALL, CPU, USD):
            if dim in text:
                return dim
        return "budget"

    def _existing(self, key: str) -> tuple[str, dict[str, float]] | None:
        """A reservation already made under `key` (a crash before its event was written). Reused as
        it is: recomputing the hold from the remaining budget would differ and conflict."""
        row = self.led.conn.execute(
            "SELECT reservation_id, state, amounts_json FROM reservations WHERE idempotency_key=?", (key,)
        ).fetchone()
        if row is None:
            return None
        if row["state"] != "reserved":
            raise LoopError(f"reservation {key} is already {row['state']} but its work was never recorded")
        return str(row["reservation_id"]), {k: float(v) for k, v in json.loads(row["amounts_json"]).items()}

    def _reserve(self, view: ExpView, n: int, attempt: int) -> dict[str, Any]:
        """Reserve one attempt of trial `n` in `request:<id>` (idempotent per loop/trial/attempt):
        one trial on its first attempt (trial 0, the incumbent's measurement, counts none), a wall
        hold and a CPU hold, each capped by the contract's per-trial minutes and what is left."""
        key = f"{view.loop_id}:t{n}:a{attempt}"
        found = self._existing(key)
        if found is not None:
            rid, amounts = found
        else:
            rem = self._remaining()
            per = float(view.created["per_trial_seconds"])
            wall, cpu = min(per, rem.get(WALL, 0.0)), min(per, rem.get(CPU, 0.0))
            if min(wall, cpu) < self.cfg.min_trial_seconds:
                dim = WALL if wall <= cpu else CPU
                raise _Stop(self._finish(view, "budget", dimension=dim, remaining=rem))
            amounts = {
                TRIALS: 1.0 if (n >= 1 and attempt == 1) else 0.0,
                WALL: _down(wall, 3),
                CPU: _down(cpu, 3),
            }
            try:
                rid = self.budget.reserve(
                    [self.request_scope], amounts, key=key, actor=self.cfg.actor
                ).reservation_id
            except BudgetDenied as exc:
                dim = self._denied_dim(exc)
                if dim == "kill_switch":
                    self._pause(view, view.state)
                raise _Stop(
                    self._finish(view, "trial_cap" if dim == TRIALS else "budget", dimension=dim)
                ) from None
        self._request_to_exploring()
        return {"reservation": rid, "amounts": amounts, "hold": amounts[WALL], "cpu": amounts[CPU]}

    def _request_to_exploring(self) -> None:
        with contextlib.suppress(LedgerError):
            state, version = self.led.request_state(self.cfg.request)
            if state in ("Contracted", "Rejected", "Inconclusive"):
                self.led.transition_request(
                    self.cfg.request,
                    "Exploring",
                    expected_version=version,
                    actor=self.cfg.actor,
                    reason="budget reserved for an experiment trial",
                )

    # ------------------------------------------------------------------ acceptance slots (G02)

    def _acceptance_slots(self) -> dict[str, Any]:
        from mlops_factory.evaluation.intake import HOLDOUT_CAP, REQUEST_CAP, Intake

        _exp, ev, _ = self._contracts()
        per_request = min(REQUEST_CAP, int(ev.max_candidates_per_request))
        per_holdout = min(HOLDOUT_CAP, int(ev.max_candidates_per_holdout))
        used_request = Intake(self.led).request_count(self.cfg.request)
        rows = self.led.conn.execute(
            "SELECT holdout, COUNT(*) AS n FROM evaluation_intake WHERE case_id=? GROUP BY holdout",
            (self.cfg.case,),
        ).fetchall()
        used_holdout = max((int(r["n"]) for r in rows), default=0)
        return {
            "ok": used_request < per_request and used_holdout < per_holdout,
            "request_used": used_request,
            "request_cap": per_request,
            "holdout_used": used_holdout,
            "holdout_cap": per_holdout,
        }

    # ------------------------------------------------------------------ observing (trial 0)

    def _storage(self, view: ExpView | None = None) -> dict[str, Any]:
        from mlops_factory.paths import dir_size_bytes
        from mlops_factory.profiles import get_profile

        cap = get_profile(self._profile(view)).storage_cap_gib * GIB
        if self.cfg.storage_cap_bytes is not None:
            cap = min(cap, int(self.cfg.storage_cap_bytes))
        used = dir_size_bytes(self.paths.factory)  # workspaces, outputs and DVC caches included
        return {"ok": used <= cap, "used_bytes": used, "cap_bytes": cap}

    def _rss_limit(self, view: ExpView | None = None) -> int:
        """The resident-memory limit of a search trial's whole process session: the profile's Factory RSS
        target (docs/design/02-mac-runtime.md), which `rss_limit_bytes` can only lower."""
        from mlops_factory.profiles import get_profile

        limit = int(get_profile(self._profile(view)).rss_target_gib * GIB)
        if self.cfg.rss_limit_bytes is not None:
            limit = min(limit, int(self.cfg.rss_limit_bytes))
        return limit

    def _observe(self, view: ExpView) -> ExpView:
        storage = self._storage(view)
        if not storage["ok"]:
            raise _Stop(self._halt(view, "storage_cap", storage=storage))
        slots = self._acceptance_slots()
        if not slots["ok"]:
            raise _Stop(self._halt(view, "acceptance_cap", slots=slots))
        base = self._base(view)
        workspace.build(
            self.root,
            self._ws(view),
            self.cfg.case,
            base,
            code_root=self._code_root(),
            code=str(view.created["executed_code"]),
        )
        if 0 not in view.trials:
            held = self._reserve(view, 0, 1)
            view = self._append(
                view,
                "trial_admitted",
                trial=0,
                proposal=-1,
                overrides={},
                params=base,
                params_digest=digest_json(base),
                hypothesis_identity=None,
                change_identity=None,
                rerun_of=None,
            )
            view = self._append(
                view,
                "attempt_reserved",
                trial=0,
                attempt=1,
                reservation=held["reservation"],
                amounts=held["amounts"],
            )
        return self._execute(view)

    # ------------------------------------------------------------------ running

    def _check_code(self, view: ExpView, ws: Path) -> None:
        """The workspace's code is the pinned code, and the stages import it (not the live tree)."""
        pinned = view.created["executed_code"]
        if workspace.workspace_code(ws) != pinned:
            raise _Stop(self._halt(view, "checkpoint_tampered", what="workspace code"))
        if str(ws) not in self._isolated:
            where = workspace.executed_package(ws)
            if where != (ws / "src" / "mlops_factory").resolve():
                raise _Stop(self._halt(view, "code_isolation_failed", imported_from_workspace=False))
            self._isolated.add(str(ws))

    def _execute(self, view: ExpView) -> ExpView:
        t = view.current_trial
        if t is None:
            return self._transition(view, "proposing", note="no open trial")
        if t.result is not None:  # the run finished before a crash; its measurement is still due
            return self._observed(view, t) if t.n == 0 else self._transition(view, "comparing", trial=t.n)
        a = t.attempt
        cur = t.attempts.get(a, {})
        if "trial_started" in cur and "trial_result" not in cur:  # lost with a crashed process
            return self._lost_attempt(view, t, a, cur)
        if a == 0 or "trial_result" in cur:
            a += 1
            held = self._reserve(view, t.n, a)
            view = self._append(
                view,
                "attempt_reserved",
                trial=t.n,
                attempt=a,
                reservation=held["reservation"],
                amounts=held["amounts"],
            )
        else:  # reserved, never started (a crash in between): use that reservation
            r = cur["attempt_reserved"]
            held = {
                "reservation": r["reservation"],
                "amounts": r["amounts"],
                "hold": r["amounts"][WALL],
                "cpu": r["amounts"][CPU],
            }
        t = view.trials[t.n]
        ws = self._ws(view)
        self._check_code(view, ws)
        code = view.created["executed_code"]
        workspace.render_params(ws, self.cfg.case, t.admitted["params"])
        log = self._ldir(view) / "logs" / f"trial-{t.n}-a{a}.log"
        lid = view.loop_id

        def on_start(pid: int, create_time: float) -> None:
            v = store.fold(self.led, lid)
            store.append(
                self.led,
                v,
                "trial_started",
                self.cfg.actor,
                detail={
                    "trial": t.n,
                    "attempt": a,
                    "pid": pid,
                    "create_time": create_time,
                    "code_digest": code,
                },
            )
            crash_point("experiment_trial_started")

        extra: dict[str, Any] = {}
        if self._tuning_on(view):  # a search loop also bounds the resident memory of the trial's session
            extra["rss_limit"] = self._rss_limit(view)
        run = self.runner(
            ws,
            self.cfg.case,
            log=log,
            timeout=float(held["hold"]),
            cpu_limit=float(held["cpu"]),
            should_stop=self.budget.stopped,
            on_start=on_start,
            on_poll=self._beat,
            poll=self.cfg.poll_seconds,
            grace=self.cfg.kill_grace_seconds,
            **extra,
        )
        view = self._fresh(view)
        actual = {TRIALS: held["amounts"][TRIALS], WALL: run.wall_seconds, CPU: run.cpu_seconds}
        self.budget.settle(held["reservation"], actual, actor=self.cfg.actor)
        over = {
            d: round(actual[d] - held["amounts"][d], 3) for d in (WALL, CPU) if actual[d] > held["amounts"][d]
        }
        rec = run.record()
        rec["log_ref"] = workspace.rel(self.paths, log) if log.is_file() else None
        tampered = workspace.workspace_code(ws) != code
        outputs = None
        if run.ok and not tampered:
            try:
                outputs = workspace.store_outputs(
                    self.root, ws, self._ldir(view) / "outputs", self.cfg.case, view.created["model"]
                )
            except (workspace.WorkspaceError, OSError, ValueError) as exc:
                rec.update(
                    failure_class="implementation_bug", transient=False, output_error=type(exc).__name__
                )
        ok = run.ok and outputs is not None
        view = self._append(
            view,
            "trial_result",
            trial=t.n,
            attempt=a,
            ok=ok,
            outputs=outputs,
            code_digest=code,
            over_hold=over,
            **rec,
        )
        if tampered:
            raise _Stop(
                self._halt(view, "checkpoint_tampered", what="workspace code changed during the trial")
            )
        if run.interrupted:
            self._pause(view, view.state, trial=t.n, attempt=a)
        if not ok:
            return self._after_failure(
                view, view.trials[t.n], str(rec["failure_class"]), bool(rec["transient"])
            )
        if t.n == 0:
            return self._observed(view, view.trials[0])
        return self._transition(view, "comparing", trial=t.n)

    def _lost_attempt(self, view: ExpView, t: Trial, a: int, cur: dict[str, Any]) -> ExpView:
        st = cur["trial_started"]
        if workspace.stop_group(int(st["pid"]), float(st["create_time"]), grace=self.cfg.kill_grace_seconds):
            view = self._append(view, "orphan_stopped", trial=t.n, attempt=a, pid=int(st["pid"]))
        rid = cur["attempt_reserved"]["reservation"]
        amounts = cur["attempt_reserved"]["amounts"]
        if self.budget.state(rid) == "reserved":
            self.budget.settle(rid, amounts, actor=self.cfg.actor)  # the hold is charged in full
        view = self._append(
            view,
            "trial_result",
            trial=t.n,
            attempt=a,
            ok=False,
            lost=True,
            failure_class="lost",
            transient=True,
            charged=amounts,
        )
        return self._after_failure(view, view.trials[t.n], "lost", True)

    def _after_failure(self, view: ExpView, t: Trial, failure: str, transient: bool) -> ExpView:
        transient_failures = sum(
            1 for x in t.attempts.values() if (x.get("trial_result") or {}).get("transient")
        )
        if transient and transient_failures <= self.cfg.transient_retries:
            return self._append(
                view,
                "retry",
                trial=t.n,
                next_attempt=t.attempt + 1,
                failure_class=failure,
                transient_failures=transient_failures,
                max_retries=self.cfg.transient_retries,
            )
        view = self._append(
            view,
            "trial_failed",
            trial=t.n,
            failure_class=failure,
            attempts=t.attempt,
            retries_exhausted=transient,
        )
        if t.n == 0:
            raise _Stop(self._halt(view, "training_failed", failure_class=failure))
        view = self._sync_study(view)
        return self._transition(view, "proposing", trial=t.n, failed=failure)

    # ------------------------------------------------------------------ comparing

    def _truth_for(self) -> devcompare.DevTruth:
        if self._truth is None:
            self._truth = devcompare.load_truth(self.root, self.cfg.case)
        return self._truth

    def _observed(self, view: ExpView, t: Trial) -> ExpView:
        assert t.result is not None
        _exp, ev, _ = self._contracts()
        truth = self._truth_for()
        scores = devcompare.load_scores(self.paths, t.result["outputs"]["predictions"], truth)
        metric = devcompare.measure(
            ev, truth, scores, seed=self.cfg.bootstrap_seed, label=f"{view.loop_id}:t0"
        )
        view = self._append(
            view,
            "observed",
            trial=0,
            outputs=t.result["outputs"],
            metric=metric,
            params=t.admitted["params"],
            split_digest=truth.split_digest,
        )
        return self._transition(view, "proposing", observed=True)

    def _compare(self, view: ExpView) -> ExpView:
        n = view.state_detail.get("trial")
        t = view.trials.get(n) if isinstance(n, int) else None
        if t is None or t.result is None or view.incumbent is None:
            raise LoopError(f"no completed trial to compare in state comparing (trial {n})")
        if t.decision is not None:  # decided before a crash: only the transition is missing
            return self._transition(
                view, "proposing", trial=t.n, outcome=t.decision["outcome"], recovered=True
            )
        _exp, ev, _ = self._contracts()
        truth = self._truth_for()
        cand = devcompare.load_scores(self.paths, t.result["outputs"]["predictions"], truth)
        inc = devcompare.load_scores(self.paths, view.incumbent["outputs"]["predictions"], truth)
        h = ExperimentHypothesis.model_validate(view.proposals[t.proposal]["hypothesis"])
        comp = devcompare.compare(
            ev,
            truth,
            cand,
            inc,
            min_effect=h.expected.min_effect,
            seed=self.cfg.bootstrap_seed,
            label=f"{view.loop_id}:t{t.n}",
        )
        outcome = "adopted" if comp["adopt"] else "kept"
        reasons = list(comp["problems"])
        d = comp.get("delta") or {}
        if comp["adopt"]:
            reasons.append(
                f"improved: delta CI low {_fmt(d.get('low'))} > threshold {comp['threshold_note']}"
            )
        elif not comp["problems"]:
            reasons.append(
                f"not_improved: delta CI low {_fmt(d.get('low'))} <= threshold {comp['threshold_note']}"
            )
        view = self._append(
            view,
            "decision",
            trial=t.n,
            outcome=outcome,
            verdict=comp["verdict"],
            claim_contradicted=comp["verdict"] == "refuted",
            incumbent_trial=view.incumbent["trial"],
            metric={"name": comp.get("metric"), **(comp.get("candidate") or {}), "rows": comp.get("rows")},
            incumbent_metric=comp.get("incumbent"),
            delta=comp.get("delta"),
            threshold=comp["threshold"],
            level=comp.get("level"),
            method=comp.get("method"),
            resamples=comp.get("resamples"),
            reasons=reasons,
            hypothesis_identity=t.admitted["hypothesis_identity"],
            allowed_changes=t.admitted.get("allowed_changes", []),
        )
        crash_point("experiment_before_tell")  # decided in the ledger, not yet told to the study
        view = self._sync_study(view)
        return self._transition(view, "proposing", trial=t.n, outcome=outcome)

    # ------------------------------------------------------------------ proposing

    def _context(self, view: ExpView) -> ProposerContext:
        exp, ev, _ = self._contracts()
        inc = view.incumbent or {}
        history = []
        for n, tr in sorted(view.trials.items()):
            if n == 0:
                continue
            dec = tr.decision or {}
            history.append(
                {
                    "trial": n,
                    "overrides": tr.admitted.get("overrides", {}),
                    "outcome": dec.get("outcome") or ("failed" if tr.failed else "open"),
                    "verdict": dec.get("verdict"),
                    "delta": dec.get("delta"),
                }
            )
        refusals = [
            {"proposal": r["proposal"], "codes": [x["code"] for x in r["refusals"]]} for r in view.refusals
        ]
        return ProposerContext(
            loop_id=view.loop_id,
            case=self.cfg.case,
            model=view.created["model"],
            metric=ev.primary_metric.name,
            metric_direction=ev.primary_metric.direction,
            better=scope.better_direction(ev),
            unit=ev.primary_metric.unit,
            allowed_changes=list(exp.allowed_changes),
            forbidden_changes=list(exp.forbidden_changes),
            space=scope.space(self.cfg.case, view.created["model"], inc.get("params", {}), exp),
            seeds=list(exp.seeds),
            incumbent={"trial": inc.get("trial"), "metric": inc.get("metric", {})},
            history=history,
            refusals=refusals,
            remaining=self._remaining(),
            # the proposer's own proposals: the points the study drew are not its answers (a fixed list of
            # range hypotheses must not be consumed by them)
            proposals_so_far=sum(1 for p in view.proposals if p.get("source") != "optuna"),
            last_trial=max((n for n in view.trials if n >= 1), default=None),
            search=self._tuning_on(view),
            trials_per_range=int((view.created.get("tuning") or {}).get("trials_per_range", 0)),
            ranges=[
                {
                    "proposal": r,
                    "ranges": info.get("ranges", {}),
                    "trials": len(info["points"]),
                    "closed": info["closed"],
                }
                for r, info in sorted(view.ranges.items())
            ],
        )

    def _open_trial(self, view: ExpView) -> ExpView | None:
        """An admitted trial that has not completed (a crash before `running`): it runs first."""
        t = view.current_trial
        if t is not None and t.n >= 1:
            return self._transition(view, "running", trial=t.n, resumed_open_trial=True)
        return None

    def _propose(self, view: ExpView) -> ExpView:
        resumed = self._open_trial(view)
        if resumed is not None:
            return resumed
        limit = int(view.created["stagnation_limit"])
        if view.stagnation >= limit:
            raise _Stop(self._finish(view, "stagnation", stagnation=view.stagnation, limit=limit))
        limits = self.budget.limits(self.request_scope) or {}
        used, _ = self.budget.usage(self.request_scope)
        if used.get(TRIALS, 0.0) + 1 > limits.get(TRIALS, 0.0) + 1e-9:
            raise _Stop(self._finish(view, "trial_cap", used=used.get(TRIALS, 0.0), limit=limits.get(TRIALS)))
        over = self._over_limit()
        if over:
            raise _Stop(self._finish(view, "budget", dimension=sorted(over)[0], over_limit=over))
        if view.refused_in_row >= self.cfg.max_refusals_in_row:
            raise _Stop(self._finish(view, "proposals_refused", in_row=view.refused_in_row))
        if view.pending_proposal is not None:
            return self._transition(view, "checking", proposal=view.pending_proposal, replayed=True)
        if self._tuning_on(view):
            view, active = self._active_range(view)
            if active is not None:
                return self._next_point(view, active)
        ctx = self._context(view)
        if isinstance(self.proposer, ClaudeProposer):
            view, answer, call = self._ask_claude(view, ctx)
        else:
            answer, call = self.proposer.answer(ctx), None
        view = self._append(
            view,
            "proposal",
            proposal=len(view.proposals),
            source=self.proposer.kind,
            call=call,
            **answer.record(),
        )
        crash_point("experiment_after_proposal")
        return self._transition(view, "checking", proposal=len(view.proposals) - 1)

    def _recover_calls(self, view: ExpView) -> ExpView:
        """After a crash: a Claude call that never reported is lost (its orphaned child is stopped and
        its hold charged; there is no answer to replay, the next proposal is a new call). A call whose
        answer was stored but whose proposal was not is replayed from the ledger, never asked again."""
        proposed = {p.get("call") for p in view.proposals}
        for k, call in sorted(view.calls.items()):
            if "claude_started" in call and "claude_result" not in call:
                child = call.get("claude_child") or {}
                stopped = verified = False
                if child.get("pid") and child.get("create_time"):
                    verified = True
                    stopped = workspace.stop_group(
                        int(child["pid"]), float(child["create_time"]), grace=self.cfg.kill_grace_seconds
                    )
                started = call["claude_started"]
                self._settle_call(
                    started["reservations"], float(started["amounts"][USD]), float(started["amounts"][WALL])
                )
                view = self._append(
                    view,
                    "claude_result",
                    call=k,
                    ok=False,
                    lost=True,
                    charged=started["amounts"],
                    orphan_stopped=stopped,
                    # a child without a recorded start time cannot be identified: never signalled
                    identity_unverified=bool(child.get("pid")) and not verified,
                )
            elif k not in proposed and (call.get("claude_result") or {}).get("answer"):
                answer = call["claude_result"]["answer"]
                view = self._append(
                    view,
                    "proposal",
                    proposal=len(view.proposals),
                    source="claude",
                    call=k,
                    replayed=True,
                    **answer,
                )
        return view

    def _settle_call(
        self, reservations: list[dict[str, Any]], usd: float, wall: float, unknown: list[str] | None = None
    ) -> None:
        """Settle a call's paired holds (W03; a cost the CLI did not report is charged as the hold and
        marked unknown, which refuses later paid reservations in those scopes)."""
        for held in reservations:
            if self.budget.state(held["id"]) != "reserved":
                continue
            actual = {USD: usd, WALL: wall} if held["scope"] == self.request_scope else {USD: usd}
            self.budget.settle(held["id"], actual, actor=self.cfg.actor, unknown=unknown or [])

    def _reserve_call(self, view: ExpView, k: int) -> tuple[list[dict[str, Any]], dict[str, float]]:
        """The call's holds: USD and wall time in the request scope, USD in `session:claude`. A hold
        already made under the call's keys (a crash before `claude_started`) is reused."""
        key_req, key_ses = f"{view.loop_id}:c{k}:request", f"{view.loop_id}:c{k}:session"
        found = self._existing(key_req)
        if found is not None:
            amounts = found[1]
        else:
            rem = self._remaining()
            usd = min(self.cfg.claude_call_usd, rem.get(USD, 0.0))
            wall = min(self.cfg.claude_timeout_seconds, rem.get(WALL, 0.0))
            if usd < self.cfg.min_call_usd:
                raise _Stop(self._finish(view, "budget", dimension=USD, remaining=rem))
            if wall < 1.0:
                raise _Stop(self._finish(view, "budget", dimension=WALL, remaining=rem))
            amounts = {USD: _down(usd, 6), WALL: _down(wall, 3)}
        reservations: list[dict[str, Any]] = []
        for scope_name, key, amt in (
            (self.request_scope, key_req, amounts),
            ("session:claude", key_ses, {USD: amounts[USD]}),
        ):
            got = self._existing(key)
            if got is not None:
                reservations.append({"id": got[0], "scope": scope_name})
                continue
            try:
                r = self.budget.reserve([scope_name], amt, key=key, actor=self.cfg.actor)
            except BudgetDenied as exc:
                for held in reservations:
                    self.budget.release(held["id"], actor=self.cfg.actor, reason="paired reservation denied")
                dim = self._denied_dim(exc)
                if dim == "kill_switch":
                    self._pause(view, "proposing")
                raise _Stop(
                    self._finish(view, "budget", dimension=dim, scope=scope_name.split(":")[0])
                ) from None
            reservations.append({"id": r.reservation_id, "scope": scope_name})
        return reservations, amounts

    def _ask_claude(self, view: ExpView, ctx: ProposerContext) -> tuple[ExpView, Answer, int]:
        from mlops_factory.harness import claude_adapter as ca

        assert isinstance(self.proposer, ClaudeProposer)
        k = len(view.calls)
        if self._cap is None:
            try:
                self._cap = ca.probe(self.proposer.executable)
            except (ca.AdapterError, OSError, ValueError) as exc:
                raise _Stop(
                    self._halt(view, "claude_unavailable", error=str(exc).split(":")[0][:40])
                ) from None
        reservations, amounts = self._reserve_call(view, k)
        self._request_to_exploring()
        usd, wall = float(amounts[USD]), float(amounts[WALL])
        req = self.proposer.request(ctx, usd_cap=usd, timeout=wall, cwd=self._ldir(view) / "claude")
        view = self._append(
            view,
            "claude_started",
            call=k,
            reservations=reservations,
            amounts=amounts,
            prompt_sha256=digest_bytes(req.prompt.encode()),
            prompt_chars=len(req.prompt),
            prompt_version=PROMPT_VERSION_SEARCH if ctx.search else PROMPT_VERSION,
        )
        lid = view.loop_id
        child: dict[str, Any] = {}

        def on_start(pid: int, create_time: float, call_id: str) -> None:
            child.update(pid=pid, create_time=create_time)
            with Ledger(self.paths.control_db) as led:
                v = store.fold(led, lid)
                store.append(
                    led,
                    v,
                    "claude_child",
                    self.cfg.actor,
                    detail={"call": k, "pid": pid, "create_time": create_time, "call_id": call_id[:64]},
                )

        box: dict[str, Any] = {}

        def call() -> None:
            try:
                box["res"] = ca.run(self._cap, req, on_start=on_start)
            except BaseException as exc:  # noqa: BLE001 - reported to the controller thread
                box["error"] = exc

        th = threading.Thread(target=call, name=f"claude-{k}", daemon=True)
        t0 = time.monotonic()
        th.start()
        interrupted = False
        while th.is_alive():
            th.join(self.cfg.poll_seconds)
            if th.is_alive() and self.budget.stopped():
                interrupted = True
                if child.get("pid"):
                    workspace.stop_group(
                        int(child["pid"]),
                        float(child.get("create_time") or 0),
                        grace=self.cfg.kill_grace_seconds,
                    )
                th.join(self.cfg.kill_grace_seconds + 5)
                break
        duration = time.monotonic() - t0
        view = self._fresh(view)
        result = box.get("res")
        if "error" in box and not interrupted:
            raise box["error"]
        if interrupted or result is None:
            self._settle_call(reservations, usd, wall)  # stopped mid-call: the hold is charged in full
            view = self._append(
                view,
                "claude_result",
                call=k,
                ok=False,
                interrupted=True,
                charged=amounts,
                duration_seconds=round(duration, 3),
            )
            self._pause(view, "proposing", during="claude_call")
        cost = result.cost_usd
        unknown = [] if cost is not None else [USD]
        charged = {USD: float(cost) if cost is not None else usd, WALL: round(min(duration, wall), 3)}
        self._settle_call(reservations, charged[USD], charged[WALL], unknown=unknown)
        if result.ok:
            answer = ClaudeProposer.parse(result.structured)
        elif result.error_class in UNAVAILABLE:
            answer = Answer("invalid", reason=f"claude unavailable: {result.error_class}")
        else:
            answer = Answer("invalid", reason=f"claude call failed: {result.error_class}")
        view = self._append(
            view,
            "claude_result",
            call=k,
            ok=result.ok,
            error_class=result.error_class,
            cost_usd=cost,
            cost_unknown=bool(unknown),
            charged=charged,
            duration_seconds=round(result.duration_seconds, 3),
            num_turns=result.num_turns if isinstance(result.num_turns, int) else None,
            stray_pids=[int(p) for p in (result.stray_pids or [])][:20],
            answer=answer.record(),  # the stored LLM result: replayed after a crash, never asked again
        )
        crash_point("experiment_after_claude_result")
        if not result.ok and result.error_class in UNAVAILABLE:
            raise _Stop(self._halt(view, "claude_unavailable", error_class=result.error_class))
        return view, answer, k

    # ------------------------------------------------------------------ checking

    def _refuse(self, view: ExpView, idx: int, refusals: list[dict[str, Any]], **detail: Any) -> ExpView:
        view = self._append(view, "proposal_refused", proposal=idx, refusals=refusals, **detail)
        view = self._sync_study(view)  # a refused search point is a failed study trial
        return self._transition(view, "proposing", proposal=idx, refused=[r["code"] for r in refusals])

    @staticmethod
    def _ran(tr: Trial) -> bool:
        return tr.result is not None or any("trial_result" in x for x in tr.attempts.values())

    def _check(self, view: ExpView) -> ExpView:
        resumed = self._open_trial(view)
        if resumed is not None:
            return resumed
        idx = view.pending_proposal
        if idx is None:
            return self._transition(view, "proposing", note="nothing to check")
        prop = view.proposals[idx]
        action = prop.get("action")
        view = self._check_claim(view, idx, prop.get("assessment"))
        if action == "stop":
            raise _Stop(self._finish(view, "proposer_done", proposal=idx, said=prop.get("reason", "")))
        if action != "propose":
            return self._refuse(
                view, idx, [{"code": "invalid_answer", "detail": str(prop.get("reason", ""))[:200]}]
            )
        try:
            h = ExperimentHypothesis.model_validate(prop.get("hypothesis"))
        except ValidationError as exc:
            fields = sorted({".".join(str(x) for x in e["loc"]) for e in exc.errors()})[:10]
            return self._refuse(
                view, idx, [{"code": "not_falsifiable", "detail": f"invalid fields: {fields}"}]
            )
        exp, ev, data = self._contracts()
        from mlops_factory.cases import case_module

        inc_params = (view.incumbent or {}).get("params") or self._base(view)
        tuning = self._tuning_on(view)
        ctx = scope.ScopeContext(
            self.cfg.case,
            self._search(view).experiment if tuning else exp,
            ev,
            data,
            dict(case_module(self.cfg.case).MODELS),
            inc_params,
            search=tuning,
        )
        refusals = [r.as_dict() for r in scope.check(h, ctx)]
        key = scope.model_key(ctx.models, h.model)
        if not refusals and key != view.created["model"]:
            refusals.append(
                {"code": "wrong_model", "detail": f"this loop studies {view.created['model']}, not {key}"}
            )
        if refusals:
            return self._refuse(view, idx, refusals)
        if h.scope.ranges:  # admitted ranges reserve nothing: each point drawn from them is a trial
            return self._admit_range(view, idx, h)
        params = scope.apply_overrides(inc_params, h.overrides())
        pdigest = digest_json(params)
        for n, tr in sorted(view.trials.items()):
            if tr.admitted.get("params_digest") == pdigest and self._ran(tr):
                return self._refuse(
                    view,
                    idx,
                    [{"code": "already_tested", "detail": f"trial {n} ran exactly these params"}],
                    trial=n,
                )
        rerun_of = next(
            (
                n
                for n, tr in sorted(view.trials.items())
                if n >= 1 and self._ran(tr) and tr.admitted.get("change_identity") == h.change_identity()
            ),
            None,
        )
        n = max(view.trials) + 1 if view.trials else 1
        storage = self._storage(view)
        if not storage["ok"]:
            raise _Stop(self._finish(view, "storage_cap", storage=storage))
        held = self._reserve(view, n, 1)
        view = self._append(
            view,
            "trial_admitted",
            trial=n,
            proposal=idx,
            overrides=h.overrides(),
            params=params,
            params_digest=pdigest,
            hypothesis_identity=h.identity(),
            change_identity=h.change_identity(),
            rerun_of=rerun_of,
            allowed_changes=scope.allowed_changes_used(h, self.cfg.case),
            expected=h.expected.model_dump(mode="json"),
            **({"tuning": prop["tuning"]} if isinstance(prop.get("tuning"), dict) else {}),
        )
        view = self._append(
            view,
            "attempt_reserved",
            trial=n,
            attempt=1,
            reservation=held["reservation"],
            amounts=held["amounts"],
        )
        return self._transition(view, "running", trial=n, rerun_of=rerun_of)

    # ------------------------------------------------------------------ search (N02)

    def _admit_range(self, view: ExpView, idx: int, h: ExperimentHypothesis) -> ExpView:
        """The ranges passed `scope.check` (before any budget): record the admitted search space. Nothing is
        reserved and no trial runs here; `proposing` draws the points one at a time."""
        space = self._search(view).space_of(h)
        view = self._close_range(view, "superseded")
        view = self._append(
            view,
            "range_admitted",
            proposal=idx,
            space_digest=space.digest,
            model=space.model,
            ranges=h.ranges_doc(),
            fixed=h.overrides(),
            dimensions=[d.model_dump(mode="json") for d in space.dimensions],
            expected=h.expected.model_dump(mode="json"),
            trials_per_range=int(view.created["tuning"]["trials_per_range"]),
        )
        return self._transition(view, "proposing", proposal=idx, range_admitted=True)

    def _close_range(self, view: ExpView, reason: str) -> ExpView:
        """Close the open range (if any): its points are drawn."""
        for r, info in sorted(view.ranges.items()):
            if not info["closed"]:
                return self._append(
                    view, "range_closed", proposal=r, reason=reason, trials=len(info["points"])
                )
        return view

    def _active_range(self, view: ExpView) -> tuple[ExpView, int | None]:
        """The admitted range that still has points to draw (the latest one), else None. A range that has
        had its `trials_per_range` points is closed here, and the proposer is asked again."""
        if not view.ranges:
            return view, None
        r = max(view.ranges)
        info = view.ranges[r]
        if info["closed"]:
            return view, None
        if len(info["points"]) >= int(info["trials_per_range"]):
            return self._close_range(view, "trials_per_range"), None
        return view, r

    def _next_point(self, view: ExpView, r: int) -> ExpView:
        """Draw one point of range proposal `r` from its study and store it as a one-point `proposal`
        (`source: optuna`). A trial a dead process asked and never told is re-issued unchanged, so a crash
        between the draw and the proposal event neither skips nor repeats a point."""
        from mlops_factory.tuning.study import StudyRefusal

        search = self._search(view)
        h = ExperimentHypothesis.model_validate(view.proposals[r]["hypothesis"])
        space = search.space_of(h)
        study = None
        try:
            study = search.study(space)
            asked = study.outstanding()
            if asked is None:
                used, _ = self.budget.usage(self.request_scope)
                asked = study.ask(used_elsewhere=round(used.get(TRIALS, 0.0)))
        except StudyRefusal as exc:
            if exc.code == "trial_cap_reached" and study is not None:
                limits = self.budget.limits(self.request_scope) or {}
                used, _ = self.budget.usage(self.request_scope)
                run = round(used.get(TRIALS, 0.0))
                if run >= int(limits.get(TRIALS, 0.0)):
                    raise _Stop(self._finish(view, "trial_cap", used=run, limit=limits.get(TRIALS))) from None
                # fewer trials ran than the request's cap: the study's cap (the profile's
                # `max_trials_per_request`) counts EVERY draw, including points the scope check refused
                # (`no_change`, `already_tested`), which ran nothing. Not counted as a trial cap.
                draws = study.request_asked()
                raise _Stop(
                    self._finish(
                        view,
                        "study_cap",
                        trials_run=run,
                        study_draws=draws,
                        refused_draws=max(0, draws - run),
                        limit=limits.get(TRIALS),
                    )
                ) from None
            raise _Stop(self._halt(view, "study_refused", code=exc.code)) from None
        crash_point("experiment_after_ask")  # asked, not yet stored: the next draw is the same trial
        point = searching_point(view.proposals[r]["hypothesis"], asked.params, asked.number, r)
        tuning = {
            "range": r,
            "study_id": study.study_id,
            "trial_number": asked.number,
            "space_digest": space.digest,
            "params": asked.params,
            "resumed": asked.resumed,
            "sampler": "tpe",
            "seed": study.seed,
            "direction": study.direction,
            "parallelism": study.parallelism,
        }
        view = self._append(
            view,
            "proposal",
            proposal=len(view.proposals),
            source="optuna",
            call=None,
            action="propose",
            reason="",
            hypothesis=point,
            tuning=tuning,
        )
        crash_point("experiment_after_point")
        return self._transition(view, "checking", proposal=len(view.proposals) - 1, search_point=True)

    def _sync_study(self, view: ExpView, *, final: bool = False) -> ExpView:
        """Reconcile the study with the ledger. For every point proposal without a `tuning_trial` event: if
        its trial ended in the ledger (decision, failure, refusal), the study is told the outcome (the dev
        value the evaluator recomputes from the stored predictions, or failed / cancelled) and the study's
        typed record is written to the ledger. A trial still open is left alone (a loop paused by the kill
        switch resumes it), unless the loop `final`ly ends: then it is cancelled. Idempotent; the ledger,
        not the study, decides what happened.

        The study is the one the draw RECORDED (`tuning.study_id`). If the current contract no longer names
        it (the v2 contract was edited), it is reached by that id only to settle the trial (`orphan`: never
        told a value, cancelled `contract_changed` when the ledger has a decision), and no study is opened
        under the edited contract. A trial the study does not hold is an explicit `tuning_sync_failed`
        event, never a silent skip."""
        if not self._tuning_on(view):
            return view
        from mlops_factory.tuning.objective import AcceptanceAccessError, ObjectiveRefusal
        from mlops_factory.tuning.study import StudyRefusal, settle_orphan_trial

        refused = {int(r["proposal"]): r for r in view.refusals}
        access: str | None = None
        for idx, prop in enumerate(view.proposals):
            tu = prop.get("tuning")
            if not isinstance(tu, dict) or idx in view.tuned or idx in view.sync_failed:
                continue
            number = int(tu["trial_number"])
            study = self._study_of(view, tu)
            if study is None:  # the study of this draw, by its recorded id
                record = settle_orphan_trial(self.paths, self.cfg.case, str(tu["study_id"]), number)
            else:
                record = next((r for r in study.trial_records() if r.tuning.trial_number == number), None)
            if record is None:
                view = self._append(
                    view,
                    "tuning_sync_failed",
                    proposal=idx,
                    study_id=tu["study_id"],
                    study_trial=number,
                    reason="study_trial_missing",
                )
                continue
            if record.state == "running":
                todo = self._study_outcome(view, idx, refused, final)
                if todo is None:
                    continue
                kind, arg = todo
                if study is None:
                    outcome: Literal["failed", "cancelled"] = "failed" if kind == "fail" else "cancelled"
                    why = "contract_changed" if kind == "tell" else str(arg)
                    record = settle_orphan_trial(
                        self.paths, self.cfg.case, str(tu["study_id"]), number, outcome=outcome, reason=why
                    )
                    assert record is not None
                else:
                    if kind == "tell":
                        t: Trial = arg
                        try:
                            result = self._search(view).value(
                                study,
                                tu["params"],
                                (t.result or {})["outputs"]["predictions"],
                                truth=self._truth_for(),
                                seed=self.cfg.bootstrap_seed,
                                label=f"{view.loop_id}:s{t.n}",
                            )
                            study.tell(number, result)
                        except ObjectiveRefusal as exc:
                            study.fail(number, exc.code)
                        except AcceptanceAccessError:
                            study.fail(number, "acceptance_access")
                            access = "acceptance_access"
                        except StudyRefusal:
                            study.fail(number, "tell_refused")
                    elif kind == "fail":
                        study.fail(number, arg)
                    else:
                        study.cancel(number, arg)
                    record = next(r for r in study.trial_records() if r.tuning.trial_number == number)
            trial = next((x for x in view.trials.values() if x.n >= 1 and x.proposal == idx), None)
            link = None
            problems: list[str] = []
            if trial is not None and trial.result is not None:
                link = trial_link.trial_workflow(trial.n, trial.result.get("outputs")).as_dict()
                problems = trial_link.link_problems(
                    [
                        (
                            trial_link.trial_workflow(x.n, (x.result or {}).get("outputs")),
                            str(x.admitted.get("params_digest")),
                        )
                        for x in view.trials.values()
                        if x.n >= 1 and x.result is not None
                    ]
                )
            view = self._append(
                view,
                "tuning_trial",
                proposal=idx,
                trial=trial.n if trial is not None else None,
                record=record.model_dump(mode="json"),
                workflow=link,
                workflow_problems=problems,
                orphan_study=study is None,
            )
        if access is not None and not final:
            raise _Stop(self._halt(view, access))
        return view

    def _study_of(self, view: ExpView, tu: Mapping[str, Any]) -> Any:
        """The open study a draw belongs to, or None when the current contract no longer names it (its name
        carries the contract's digest: an edited v2 contract would open a NEW, empty study)."""
        from mlops_factory.tuning.space import SpaceRefusal
        from mlops_factory.tuning.study import StudyRefusal, study_name

        try:
            search = self._search(view)
            h = ExperimentHypothesis.model_validate(view.proposals[int(tu["range"])]["hypothesis"])
            space = search.space_of(h)
            if study_name(self.cfg.case, search.experiment, space, self.cfg.request) != tu["study_id"]:
                return None
            return search.study(space)
        except (SpaceRefusal, StudyRefusal, DocumentError, OSError):
            return None

    @staticmethod
    def _study_outcome(
        view: ExpView, idx: int, refused: dict[int, dict[str, Any]], final: bool
    ) -> tuple[str, Any] | None:
        """What the ledger says happened to the point proposal `idx`: ("tell", trial), ("fail", reason),
        ("cancel", reason), or None while it is still open."""
        import re

        def code(text: str) -> str:
            return re.sub(r"[^a-z0-9_]", "_", text.lower())[:64] or "failed"

        if idx in refused:
            first = (refused[idx].get("refusals") or [{}])[0].get("code", "refused")
            return "fail", code(f"refused_{first}")
        t = next((x for x in view.trials.values() if x.n >= 1 and x.proposal == idx), None)
        if t is None:
            return ("cancel", "not_run") if final else None
        if t.decision is not None:
            return "tell", t
        if t.failed is not None:
            fc = str(t.failed.get("failure_class") or "failed")
            if fc in ("abandoned", "not_run", "cancelled"):
                return "cancel", code(fc)
            return "fail", code(fc)
        return ("cancel", "abandoned") if final else None

    def _check_claim(self, view: ExpView, idx: int, assessment: Any) -> ExpView:
        """The proposer's reading of a past trial is a claim: compared with the stored decision and
        recorded when it contradicts it. It never changes a decision."""
        if not isinstance(assessment, dict) or "trial" not in assessment:
            return view
        if any(c.get("proposal") == idx for c in view.claims):  # already compared (a replay)
            return view
        trial = assessment.get("trial")
        claimed = assessment.get("verdict")
        tr = view.trials.get(trial) if isinstance(trial, int) else None
        if tr is None or tr.decision is None:
            measured = "unknown_trial" if tr is None else "undecided"
        else:
            measured = "improved" if tr.decision["outcome"] == "adopted" else "not_improved"
        if claimed != measured:
            view = self._append(
                view,
                "claim_refused",
                proposal=idx,
                trial=trial if isinstance(trial, int) else None,
                claimed=str(claimed)[:20],
                measured=measured,
                delta=(tr.decision or {}).get("delta") if tr else None,
            )
        return view

    # ------------------------------------------------------------------ finishing

    def _finish(self, view: ExpView, reason: str, **detail: Any) -> ExpView:
        view = self._fresh(view)
        if view.observation is None:  # the incumbent was never measured: nothing to keep or freeze
            return self._halt(view, reason, stop_rule=detail)
        view = self._end_open_work(view)
        best = view.incumbent or {}
        common = {
            "reason": reason,
            "stop_rule": detail,
            "trials": view.trial_count,
            "stagnation": view.stagnation,
            "best_trial": best.get("trial"),
        }
        if not best or best.get("trial") in (None, 0):
            self._request_to("Stopped", f"experiment loop kept the incumbent ({reason})")
            view = self._transition(view, "kept", outcome="incumbent_kept", **common)
            self._write_report(view)
            return view
        slots = self._acceptance_slots()
        if not slots["ok"]:
            self._request_to("Stopped", "experiment loop: no acceptance slot left")
            view = self._transition(view, "halted", outcome="acceptance_cap", slots=slots, **common)
            self._write_report(view)
            return view
        start = view.trials[0]
        _exp, ev, _ = self._contracts()
        truth = self._truth_for()
        assert start.result is not None
        final = devcompare.compare(
            ev,
            truth,
            devcompare.load_scores(self.paths, best["outputs"]["predictions"], truth),
            devcompare.load_scores(self.paths, start.result["outputs"]["predictions"], truth),
            min_effect=1e-12,
            seed=self.cfg.bootstrap_seed,
            label=f"{view.loop_id}:final",
        )
        if not final["adopt"]:
            self._request_to("Stopped", f"experiment loop kept the incumbent ({reason})")
            view = self._transition(view, "kept", outcome="incumbent_kept", final_comparison=final, **common)
            self._write_report(view)
            return view
        if view.created.get("code_root") == "test_hook":  # never a candidate: the code is not the project's
            self._request_to("Stopped", "experiment loop ran a test hook: not frozen")
            view = self._transition(
                view, "halted", outcome="test_hook_not_frozen", final_comparison=final, **common
            )
            self._write_report(view)
            return view
        ref, digest = self._write_frozen(view, best, final, slots)
        self._request_to("Frozen", f"experiment loop froze trial {best['trial']}")
        view = self._transition(
            view,
            "frozen",
            outcome="candidate_frozen",
            frozen_ref=ref,
            frozen_digest=digest,
            final_comparison=final,
            **common,
        )
        self._write_report(view)
        return view

    def _write_frozen(
        self, view: ExpView, best: dict[str, Any], final: dict[str, Any], slots: dict[str, Any]
    ) -> tuple[str, str]:
        t = view.trials[int(best["trial"])]
        prop = view.proposals[t.proposal]
        pins = view.created["pins"]
        doc = {
            "schema_version": "factory.experiment.frozen/v1",
            "case": self.cfg.case,
            "request": self.cfg.request,
            "loop": view.loop_id,
            "trial": t.n,
            "model": view.created["model"],
            "params": t.admitted["params"],
            "params_digest": t.admitted["params_digest"],
            "overrides_from_start": _diff(view.trials[0].admitted["params"], t.admitted["params"]),
            "hypothesis": prop.get("hypothesis"),
            "evidence": (t.result or {}).get("outputs"),
            "code_root": view.created["code_root"],
            "executed_code": view.created["executed_code"],
            "trial_code_digest": (t.result or {}).get("code_digest"),
            "in_process_code": pins.get("in_process_code"),
            "uv_lock": pins.get("uv_lock"),
            "source_snapshot": view.created["source_snapshot"],
            "dev_comparison_with_start": final,
            **self._frozen_search(view, t),
            "acceptance_slots": slots,
            "contracts": {k: v for k, v in pins.items() if k.endswith("_contract") or k == "budget_policy"},
            "note": (
                "dev evidence only; R02 freeze builds the candidate bundle (it must first check that "
                "the live package's code_digest equals executed_code), G02 acceptance judges it"
            ),
        }
        data = canonical_bytes(doc)
        p = self._ldir(view) / "frozen.json"
        p.write_bytes(data)
        return workspace.rel(self.paths, p), digest_bytes(data)

    def _frozen_search(self, view: ExpView, t: Trial) -> dict[str, Any]:
        """The frozen candidate's search provenance (search loops): which study trial it is, how many were
        searched, and that its dev value is the best of them (optimistic), never an acceptance result."""
        tu = t.admitted.get("tuning")
        if not isinstance(tu, dict):
            return {}
        records = [e["record"] for e in view.tuned.values()]
        return {
            "search": {
                "study_id": tu.get("study_id"),
                "trial_number": tu.get("trial_number"),
                "space_digest": tu.get("space_digest"),
                "sampler": tu.get("sampler"),
                "seed": tu.get("seed"),
                "parallelism": tu.get("parallelism"),
                "trials_searched": len(records),
                "trials_complete": sum(1 for r in records if r.get("state") == "complete"),
                "ranges": {str(r): info.get("ranges") for r, info in sorted(view.ranges.items())},
                "selection": (
                    "the loop's adopted-incumbent chain: this trial's paired delta CI lower bound beat the "
                    "previous incumbent's"
                ),
                "dev_value_is_optimistic_after_selection": True,
                "note": (
                    "this trial is the end of the loop's adopted-incumbent chain among the searched trials; "
                    "its dev value is optimistic after that selection and is not an acceptance result"
                ),
            }
        }

    def _write_report(self, view: ExpView) -> None:
        with contextlib.suppress(OSError):
            d = self.paths.reports / "experiment"
            d.mkdir(parents=True, exist_ok=True)
            tmp = d / f".{view.loop_id}.json.tmp"
            tmp.write_bytes(canonical_bytes(summary(self._fresh(view), self.led)))
            os.replace(tmp, d / f"{view.loop_id}.json")

    def _result(self, view: ExpView) -> dict[str, Any]:
        out = summary(view, self.led)
        out["exit_code"] = EXIT.get(view.state, 1)
        return out


def searching_point(
    range_hypothesis: Mapping[str, Any], point: Mapping[str, Any], number: int, range_proposal: int
) -> dict[str, Any]:
    from mlops_factory.loops.experiment import searching

    return searching.point_hypothesis(range_hypothesis, point, number=number, range_proposal=range_proposal)


def _diff(a: Mapping[str, Any], b: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k in sorted(set(a) | set(b)):
        path = f"{prefix}{k}"
        va, vb = a.get(k), b.get(k)
        if isinstance(va, Mapping) and isinstance(vb, Mapping):
            out.update(_diff(va, vb, path + "."))
        elif va != vb:
            out[path] = vb
    return out


def summary(view: ExpView, led: Ledger) -> dict[str, Any]:
    """The loop's state for people and tools: ids, counts, metrics and digests (never rows)."""
    trials = []
    for n, t in sorted(view.trials.items()):
        dec = t.decision or {}
        trials.append(
            {
                "trial": n,
                "proposal": t.proposal,
                "overrides": t.admitted.get("overrides", {}),
                "rerun_of": t.admitted.get("rerun_of"),
                "attempts": t.attempt,
                "outcome": (
                    "observed"
                    if n == 0 and t.result
                    else dec.get("outcome") or ((t.failed or {}).get("failure_class") and "failed") or "open"
                ),
                "failure_class": (t.failed or {}).get("failure_class"),
                "verdict": dec.get("verdict"),
                "metric": dec.get("metric") if n else (view.observation or {}).get("metric"),
                "delta": dec.get("delta"),
                "run": ((t.result or {}).get("outputs") or {}).get("run"),
            }
        )
    budget = Budget(led)
    scope_name = f"request:{view.request}"
    used, unknown = budget.usage(scope_name)
    searched = None
    if (view.created.get("tuning") or {}).get("enabled"):
        records = {i: e["record"] for i, e in sorted(view.tuned.items())}
        searched = {
            "sampler": view.created["tuning"].get("sampler"),
            "seed": view.created["tuning"].get("seed"),
            "trials_per_range": view.created["tuning"].get("trials_per_range"),
            "ranges": [
                {
                    "proposal": r,
                    "space_digest": info.get("space_digest"),
                    "ranges": info.get("ranges"),
                    "points": len(info["points"]),
                    "closed": info["closed"],
                }
                for r, info in sorted(view.ranges.items())
            ],
            "trials": [
                {
                    "proposal": i,
                    "trial": (view.tuned[i].get("trial")),
                    "study_trial": rec["tuning"]["trial_number"],
                    "state": rec["state"],
                    "reason": rec.get("outcome_reason"),
                    "value": rec.get("value"),
                    "params": rec["params"],
                }
                for i, rec in records.items()
            ],
            "dev_values_are_optimistic_after_selection": True,
        }
    return {
        **({"search": searched} if searched is not None else {}),
        "schema_version": "factory.experiment.result/v1",
        "loop": view.loop_id,
        "case": view.case,
        "request": view.request,
        "state": view.state,
        "reason": view.reason,
        "final": view.final,
        "incumbent_trial": (view.incumbent or {}).get("trial"),
        "trials": trials,
        "proposals": len(view.proposals),
        "refused_proposals": len(view.refusals),
        "claims_refused": len(view.claims),
        "stagnation": view.stagnation,
        "resumes": view.resumes,
        "budget": {"limits": budget.limits(scope_name), "used": used, "unknown": sorted(unknown)},
        "executed_code": view.created.get("executed_code"),
        "code_root": view.created.get("code_root"),
        "chain_ok": not led.verify_chain(),
    }


def load_hypotheses(path: Path) -> DeterministicProposer:
    return DeterministicProposer.from_file(path)


def clean(root: Path, request: str | None = None) -> dict[str, Any]:
    """Delete the workspaces of finished loops (of `request`, or all) and every per-code DVC cache no
    open loop needs. Holds the experiment lease meanwhile, so no loop runs while caches go."""
    paths = FactoryPaths(root)
    with Ledger(paths.control_db) as led:
        store.acquire_lease(led, f"experiment-clean:{os.getpid()}")
        try:
            removed, keep = [], set()
            for lid in store.all_loops(led):
                v = store.fold(led, lid)
                if v.state not in store.FINAL:
                    if v.created.get("executed_code"):
                        keep.add(str(v.created["executed_code"]))
                    continue
                if request is None or v.request == request:
                    ws = workspace.loop_dir(paths, lid) / "workspace"
                    if ws.exists():
                        shutil.rmtree(ws)
                        removed.append(lid)
            caches = workspace.prune_caches(paths, keep)
        finally:
            store.release_lease(led)
    return {"removed_workspaces": removed, "removed_caches": caches, "kept_caches": len(keep)}


def remove_workspace(root: Path, loop: str) -> None:
    """Delete a finished loop's workspace (its outputs, logs and frozen spec stay)."""
    ws = workspace.loop_dir(FactoryPaths(root), loop) / "workspace"
    if ws.exists():
        shutil.rmtree(ws)
