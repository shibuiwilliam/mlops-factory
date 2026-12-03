"""The factory-improvement loop (L03): fixed tasks, like-with-like comparisons, candidates, promotion.

Comparisons. A comparison runs every task of one split of the fixed task set (`taskset`) under every
arm, `repeats` times, in a fixed interleaved order (repeat, task, arm). An arm is a harness version
(the H04 loop's configuration) and a mode: `single_shot` (one Claude call, then the harness's checks)
or `dev_loop` (up to the resources' fixes). Every run gets a fresh project built from the same
starting files (`workspace.build`), the same resources (dev-loop limits fixed before the loop starts)
and the same Claude model id (`--model` on every call). The comparison's spec, including the pins of
the task set, the scorer and harness code, the files copied into each project and the evaluator, is
fixed when it is created; its id is the spec's digest.

Before every run the pins are compared with the current files: any change invalidates the comparison
(terminal; X19 for factory trials). The kill switch pauses it, and a running development loop is
stopped through its own kill switch; the comparison's budget pauses it before a run it cannot fully
cover. A new process resumes a comparison where its events end: a run whose loop finished is scored,
not run again; a run whose loop was interrupted is resumed by the H04 loop (which never re-runs a lost
Claude call); a run that never started its loop is built again.

Candidates. `propose` builds a candidate from a RECORDED failure (`candidates.build`) or refuses it
before anything runs. `evaluate` compares the candidate with its base on the held-out regression split
(both `dev_loop`, `promotion.repeats` repeats, at most `promotion.max_candidates` candidates per
version of the set) and records the fixed verdict (`measures.promotion_verdict`). The dev split is for
exploring; `compare` refuses the regression split. `promote` is a person's decision: a factory admin's
G03 token, never a claimed name or role; it appends a new numbered harness version to the registry,
which is separate from the product evaluator's version.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from mlops_factory.canonical import canonical_bytes, digest_json
from mlops_factory.control.budget import STOP_FLAG, Budget, BudgetDenied
from mlops_factory.control.ledger import Ledger
from mlops_factory.loops.factory import candidates, store, taskset, workspace
from mlops_factory.loops.factory.measures import (
    FactoryReport,
    RunMeasures,
    Verdict,
    build_report,
    measure_run,
    promotion_verdict,
)
from mlops_factory.loops.factory.store import ACTOR, FactoryLoopError
from mlops_factory.paths import FactoryPaths

SPEC_SCHEMA = "factory.factory-loop.comparison/v1"
MODES = ("single_shot", "dev_loop")
DEFAULT_MODEL = "scripted-claude"
MODEL_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:\-]{0,99}")
USD = "llm_usd_estimated"
NON_HUMAN_ACTORS = (ACTOR, "dev-loop", "claude-loop", "experiment-loop", "ops-loop")
WATCH_SECONDS = 0.2
MAX_RUN_RETRIES = 2
"""A run whose development loop fails for the harness's own reason (an exception in the loop:
`harness_error`, or one escaping it) starts again from the same files at most this often (the design's
bound for transient failures); then the comparison pauses for a person."""
HARNESS_FAILURES = ("harness_error",)
LOOP_SETTINGS = ".claude/loop-settings.json"
GIT_DENY_WRITE = "./.git"
GIT_DENY_EDIT = "Edit(./.git/**)"
HARDENING = (
    "snapshot_git_unhardened",
    "snapshot_accepts_unsafe_git_config",
    "loop_settings_allow_git_writes",
    "dev_loop_does_not_pin_git_control_files",
    "pytest_fast_check_writes_bytecode",
)
"""What a real-CLI comparison needs (H08, ADR-0060; ADR-0056 N1: a run repository's config written by
Claude, e.g. `core.fsmonitor`, ran code in the harness process when the snapshot called git). Each item
names what `hardening_problems` found missing; the scripted CLI never writes `.git` and needs none."""


def _probe_repository(work: Path) -> tuple[Path, Path]:
    """A throwaway repository whose config names an fsmonitor hook and whose hooks directory has an
    index hook; both write `sentinel` when run. Returns (repository, sentinel)."""
    from mlops_factory.snapshot import git_env

    repo, sentinel, hook = work / "repo", work / "ran", work / "trap.sh"
    hook.write_text(f'#!/bin/sh\necho ran >> "{sentinel}"\nexit 1\n', encoding="utf-8")
    hook.chmod(0o755)
    git = shutil.which("git") or "git"
    subprocess.run(
        [git, "init", "-q", "--template=", str(repo)],
        env=git_env(),
        capture_output=True,
        timeout=60,
        check=True,
    )
    (repo / "a.txt").write_text("a\n", encoding="utf-8")
    (repo / ".git" / "hooks").mkdir()
    shutil.copy2(hook, repo / ".git" / "hooks" / "post-index-change")
    with (repo / ".git" / "config").open("a", encoding="utf-8") as fh:
        fh.write(f'[core]\n\tfsmonitor = "{hook}"\n')
    return repo, sentinel


def hardening_problems() -> list[str]:
    """What of the harness hardening (`HARDENING`) is missing here, found by exercising it, not by
    reading flags: the snapshot's git calls on a probe repository whose config names an fsmonitor hook
    (the hook must never run, and the snapshot must refuse the work tree), the loop settings every run
    project gets (`workspace.layer_sources`) must deny writes to `.git` in the sandbox and to the edit
    tools, the development loop must pin the probe's `.git/config` and hook, and a `pytest` fast check
    must run without writing bytecode. Writes only to a temporary directory it removes; runs no CLI."""
    from mlops_factory import snapshot
    from mlops_factory.loops import checks, protected

    problems: list[str] = []
    with tempfile.TemporaryDirectory(prefix="factory-hardening-") as tmp:
        try:
            repo, sentinel = _probe_repository(Path(tmp))
            snapshot.git_lines(repo, "ls-files", "-z", "--cached", "--others", "--exclude-standard")
            try:
                snapshot.take_snapshot(repo)
                refused: tuple[str, ...] = ()
            except snapshot.SnapshotRefused as exc:
                refused = exc.reasons
            if sentinel.exists():
                problems.append("snapshot_git_unhardened")
            if "core.fsmonitor" not in refused:
                problems.append("snapshot_accepts_unsafe_git_config")
            pinned = protected.git_control(repo)
            if not {".git/config", ".git/hooks/post-index-change"} <= set(pinned):
                problems.append("dev_loop_does_not_pin_git_control_files")
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):  # the probe itself failed
            problems += ["snapshot_git_unhardened", "dev_loop_does_not_pin_git_control_files"]
    try:
        settings = json.loads(workspace.layer_sources()[LOOP_SETTINGS].read_text(encoding="utf-8"))
        sandbox = settings.get("sandbox", {})
        ok = (
            sandbox.get("enabled") is True
            and GIT_DENY_WRITE in sandbox.get("filesystem", {}).get("denyWrite", [])
            and GIT_DENY_EDIT in settings.get("permissions", {}).get("deny", [])
        )
    except (OSError, ValueError, KeyError, AttributeError, TypeError):
        ok = False
    if not ok:
        problems.append("loop_settings_allow_git_writes")
    if checks.check_env("pytest").get("PYTHONDONTWRITEBYTECODE") != "1":
        problems.append("pytest_fast_check_writes_bytecode")
    return [p for p in HARDENING if p in problems]


@dataclass(frozen=True)
class HarnessFailure:
    """The run's development loop failed for the harness's own reason (not an outcome to score)."""

    error: str


class ClaudeUnavailable(FactoryLoopError):
    """The real Claude CLI could not be probed (its pin cannot be computed)."""


class Refused(FactoryLoopError):
    """The request is refused (codes say why); nothing ran."""

    def __init__(self, codes: list[str]) -> None:
        super().__init__("refused: " + ", ".join(codes))
        self.codes = codes


def parse_arm(text: str) -> tuple[str, str]:
    """`mode@harness` (e.g. `dev_loop@h04-default`)."""
    mode, sep, harness = text.partition("@")
    if not sep or mode not in MODES or not harness:
        raise Refused([f"bad_arm:{text[:60]}"])
    return mode, harness


class FactoryLoop:
    def __init__(
        self,
        root: Path,
        *,
        tasks_dir: Path | None = None,
        claude: str = "scripted",
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.basis = "scripted" if claude == "scripted" else "real"
        if self.basis == "real":  # before anything is written: only with the hardened harness (H08)
            missing = hardening_problems()
            if missing:
                raise Refused([f"real_cli_blocked:{m}" for m in missing])
        self.root = root.resolve()
        self.paths = FactoryPaths(self.root)
        self.paths.runtime.mkdir(parents=True, exist_ok=True)
        self.ts = taskset.load(tasks_dir)
        self.claude = claude if self.basis == "scripted" else (shutil.which(claude) or claude)
        self.led = Ledger(self.paths.control_db, clock=clock)
        self.budget = Budget(self.led)
        self.workspace = self.paths.runtime / "factory_loop"

    def close(self) -> None:
        self.led.close()

    def __enter__(self) -> FactoryLoop:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ------------------------------------------------------------------------------------ pins

    def pins(self) -> dict[str, str]:
        """The current pins, the task set re-read from disk (not the copy loaded at start). With a
        real CLI also its path and `--version` (`claude_cli`); `ClaudeUnavailable` if it cannot be
        probed."""
        now = taskset.pins(self.ts)
        now["task_set"] = digest_json(taskset.dir_digests(self.ts.root))
        if self.basis == "real":
            now["claude_cli"] = digest_json(self.cli())
        return now

    def cli(self) -> dict[str, str]:
        """The real CLI's resolved path and version (what the comparison pins)."""
        from mlops_factory.harness import claude_adapter as ca

        try:
            cap = ca.probe(self.claude)
        except (ca.AdapterError, OSError, ValueError) as exc:
            raise ClaudeUnavailable(type(exc).__name__) from exc
        return {"path": str(Path(cap.executable).resolve()), "version": str(cap.version)[:200]}

    # ------------------------------------------------------------------------------------ comparisons

    def _spec(
        self,
        arms: Sequence[dict[str, Any]],
        *,
        split: str,
        repeats: int,
        model: str,
        tasks: Sequence[str] | None,
        candidate: str | None,
    ) -> dict[str, Any]:
        if not 1 <= repeats <= 10:
            raise Refused(["bad_repeats"])
        if not MODEL_ID.fullmatch(model):
            raise Refused(["bad_model"])
        if self.basis == "real" and model == DEFAULT_MODEL:
            raise Refused(["model_required: a real CLI needs an explicit --model"])
        names = self.ts.split(split)
        chosen = list(tasks) if tasks else names
        if not chosen or any(t not in names for t in chosen) or len(set(chosen)) != len(chosen):
            raise Refused([f"tasks_not_in_split:{split}"])
        try:
            pins = self.pins()
        except ClaudeUnavailable as exc:
            raise Refused([f"claude_unavailable:{exc}"]) from None
        if pins["task_set"] != self.ts.digest:
            raise Refused(["task_set_changed_while_loading"])
        res = self.ts.scoring.resources
        runs = [
            {"index": i, "task": t, "arm": a["name"], "repeat": r}
            for i, (r, t, a) in enumerate(
                ((r, t, a) for r in range(1, repeats + 1) for t in chosen for a in arms), start=1
            )
        ]
        return {
            "schema_version": SPEC_SCHEMA,
            "task_set": self.ts.digest,
            "task_set_version": self.ts.index.version,
            "split": split,
            "tasks": [
                {
                    "name": t,
                    "digest": self.ts.task_digest(t),
                    "task_id": self.ts.tasks[t].task_id,
                    "acceptance": self.ts.tasks[t].acceptance_digest(),
                    "key": self.ts.tasks[t].content_key(),
                }
                for t in chosen
            ],
            "arms": list(arms),
            "repeats": repeats,
            "model": model,
            "basis": self.basis,
            "cli": self.cli() if self.basis == "real" else {"path": "scripted"},
            "resources": {"wall_seconds": res.wall_seconds, USD: res.llm_usd_estimated, "fixes": res.fixes},
            "budget": self.ts.scoring.comparison_budget.model_dump(mode="json"),
            "pins": pins,
            "candidate": candidate,
            "runs": runs,
        }

    def _arm(self, name: str, mode: str, version: taskset.HarnessVersion) -> dict[str, Any]:
        return {
            "name": name,
            "mode": mode,
            "harness": version.model_dump(mode="json"),
            "harness_digest": version.digest,
        }

    @staticmethod
    def comparison_id(spec: dict[str, Any]) -> str:
        return "fcmp-" + digest_json(spec)[7:19]

    def _open(self, spec: dict[str, Any], extra: Sequence[tuple[str, int, str, dict[str, Any]]] = ()) -> str:
        """Create the comparison (with `extra` appends in the same transaction), or find it."""
        digest = digest_json(spec)
        cmp_id = self.comparison_id(spec)
        if store.exists(self.led, cmp_id):
            have = store.fold_comparison(self.led, cmp_id)
            if digest_json(have.spec) != digest:
                raise FactoryLoopError(f"{cmp_id} exists with another spec (digest prefix collision)")
            return cmp_id
        scope = f"factory_loop:{cmp_id}"
        if self.budget.limits(scope) is None:
            self.budget.set_limits(
                scope, dict(spec["budget"]), source=f"factory task set v{spec['task_set_version']}"
            )
        created = {"spec": spec, "spec_digest": digest, "task_set_root": str(self.ts.root)}
        store.append(self.led, [(cmp_id, -1, "created", created), *extra])
        return cmp_id

    def held_out_keys(self) -> dict[str, str]:
        """{content key: name} of every task ever held out: this repository's fixture regression
        tasks and the regression tasks of every comparison in the ledger."""
        known: dict[str, str] = {}
        with contextlib.suppress(taskset.TaskSetError, OSError):
            known |= taskset.held_out_keys(taskset.load(taskset.default_dir()))
        for cid in store.ids(self.led, "fcmp-"):
            spec = store.fold_comparison(self.led, cid).spec
            if spec.get("split") == "regression":
                known |= {t["key"]: t["name"] for t in spec["tasks"] if t.get("key")}
        known |= taskset.held_out_keys(self.ts)
        return known

    def compare(
        self,
        arms: Sequence[str],
        *,
        split: str = "dev",
        repeats: int = 1,
        model: str = DEFAULT_MODEL,
        tasks: Sequence[str] | None = None,
        max_runs: int | None = None,
    ) -> dict[str, Any]:
        """Create (or resume the identical) comparison of `arms` (`mode@harness`) on a split."""
        if split == "regression":
            raise Refused(["regression_held_out: only a candidate's evaluation runs the regression split"])
        specs = []
        for text in arms:
            mode, name = parse_arm(text)
            try:
                version = self.ts.version(name)
            except taskset.TaskSetError:
                raise Refused([f"unknown_harness:{name[:40]}"]) from None
            specs.append(self._arm(f"{mode}@{version.name}", mode, version))
        if len({a["name"] for a in specs}) != len(specs) or len(specs) < 2:
            raise Refused(["arms_not_distinct"])
        spec = self._spec(specs, split=split, repeats=repeats, model=model, tasks=tasks, candidate=None)
        held = self.held_out_keys()
        relabelled = [t["name"] for t in spec["tasks"] if t["key"] in held]
        if relabelled:
            raise Refused([f"held_out_task:{n}" for n in relabelled])
        cmp_id = self._open(spec)
        return self.run(cmp_id, max_runs=max_runs)

    def run(self, cmp_id: str, *, max_runs: int | None = None) -> dict[str, Any]:
        """Work on a comparison until it is complete, paused, invalidated or `max_runs` runs ran."""
        view = store.fold_comparison(self.led, cmp_id)
        if view.state in ("completed", "invalidated"):
            return self.status(cmp_id)
        if view.spec["basis"] != self.basis:
            raise Refused([f"basis_mismatch:{view.spec['basis']}"])
        if view.task_set_root is not None and view.task_set_root != str(self.ts.root):
            # another task set than the one the comparison was created with: nothing is recorded
            raise Refused(["task_set_location: resume with the task set the comparison was created with"])
        prev = store.acquire_lease(self.led, cmp_id)
        try:
            self._drive(cmp_id, prev, max_runs)
        finally:
            store.release_lease(self.led, cmp_id)
        return self.status(cmp_id)

    def _drive(self, cmp_id: str, prev: dict[str, Any] | None, max_runs: int | None) -> None:
        executed, announced = 0, False
        while True:
            view = store.fold_comparison(self.led, cmp_id)
            if view.state in ("completed", "invalidated"):
                return
            todo = [r for r in view.runs if int(r["index"]) not in view.finished]
            reason = self._guard(view)
            if reason is not None and reason[0] == "invalidated":
                return
            if not todo:  # recording the end is not work: only the pins matter here
                self._complete(view)
                return
            if reason is not None:
                if view.state != "paused" or (view.paused or {}).get("reason") != reason[0]:
                    store.append(self.led, [(cmp_id, view.seq, "paused", {"reason": reason[0], **reason[1]})])
                return
            if max_runs is not None and executed >= max_runs:
                return
            if not announced and (view.state == "paused" or view.started):
                holder = prev["pid"] if prev and prev["pid"] != os.getpid() else None
                store.append(
                    self.led,
                    [(cmp_id, view.seq, "resumed", {"pid": os.getpid(), "previous_pid": holder})],
                )
                view = store.fold_comparison(self.led, cmp_id)
            announced = True
            outcome = self._run_one(view, todo[0])
            executed += 1
            if outcome is not None:
                view = store.fold_comparison(self.led, cmp_id)
                store.append(self.led, [(cmp_id, view.seq, "paused", outcome)])
                return

    def _guard(self, view: store.ComparisonView) -> tuple[str, dict[str, Any]] | None:
        try:
            now = self.pins()
        except ClaudeUnavailable:
            return "claude_unavailable", {}
        changed = taskset.changed_pins(view.spec["pins"], now)
        if changed:
            store.append(
                self.led,
                [(view.cmp_id, view.seq, "invalidated", {"groups": changed, "finished": len(view.finished)})],
            )
            for idx, started in view.started.items():
                if idx not in view.finished:
                    self.budget.release(started["reservation"], actor=ACTOR, reason="comparison invalidated")
            return "invalidated", {}  # terminal
        if self.budget.stopped():
            return "kill_switch", {}
        used, _ = self.budget.usage(f"factory_loop:{view.cmp_id}")
        if used.get("wall_seconds", 0.0) >= float(view.spec["budget"]["wall_seconds"]):
            return "time_budget", {"used_seconds": round(used.get("wall_seconds", 0.0), 3)}
        return None

    # ------------------------------------------------------------------------------------ one run

    def _run_dir(self, cmp_id: str, index: int) -> Path:
        return self.workspace / cmp_id / f"r{index:03d}"

    def _run_one(self, view: store.ComparisonView, run: dict[str, Any]) -> dict[str, Any] | None:
        """Start, build, execute and score one run. A pause (dict) or None when it finished."""
        idx = int(run["index"])
        task = self.ts.tasks[run["task"]]
        arm = next(a for a in view.spec["arms"] if a["name"] == run["arm"])
        run_dir = self._run_dir(view.cmp_id, idx)
        project = run_dir / workspace.PROJECT
        res_key = f"{view.cmp_id}:r{idx}:run"
        if idx not in view.started:
            try:
                reservation = self.budget.reserve(
                    [f"factory_loop:{view.cmp_id}"],
                    {USD: float(view.spec["resources"][USD]), "wall_seconds": 0.0},
                    key=res_key,
                    actor=ACTOR,
                )
            except BudgetDenied as exc:
                if self.budget.stopped():
                    return {"reason": "kill_switch", "index": idx}
                return {"reason": "cost_budget", "index": idx, "error": str(exc)[:200]}
            store.append(
                self.led,
                [
                    (
                        view.cmp_id,
                        view.seq,
                        "run_started",
                        {**run, "reservation": reservation.reservation_id},
                    )
                ],
            )
            view = store.fold_comparison(self.led, view.cmp_id)
        retries: list[dict[str, Any]] = []
        try:
            while True:
                view = store.fold_comparison(self.led, view.cmp_id)
                retries = view.retries.get(idx, [])
                retired = bool(retries) and retries[-1]["seq"] > view.built_seq.get(idx, 0)
                if idx not in view.built or retired or not self._has_loop(project, task.task_id):
                    view = self._build(
                        view, run, task, arm, run_dir, keep_as=f"failed-{len(retries)}" if retired else None
                    )
                shim = str(run_dir / "fake-claude" / "claude") if self.basis == "scripted" else self.claude
                built = view.built[idx]
                outcome: str | HarnessFailure | None = None
                if not workspace.tampered(project, built.get("git_state")):
                    outcome = self._execute(project, task, arm, shim, view.spec["model"])
                if isinstance(outcome, HarnessFailure):
                    if len(retries) >= MAX_RUN_RETRIES:
                        return {
                            "reason": "harness_error",
                            "index": idx,
                            "error": outcome.error,
                            "retries": len(retries),
                        }
                    usd, wall, unknown = self._run_usage(project, task.task_id)
                    store.append(
                        self.led,
                        [
                            (
                                view.cmp_id,
                                view.seq,
                                "run_retry",
                                {
                                    "index": idx,
                                    "attempt": len(retries) + 1,
                                    "error": outcome.error,
                                    "usd": usd,
                                    "wall_seconds": wall,
                                    "cost_unknown": unknown,
                                },
                            )
                        ],
                    )
                    continue  # the same run again, from the same starting files
                if outcome is not None:
                    return {"reason": outcome, "index": idx}
                # a tampered repository is never handed to the loop (or git) again: it is scored as is
                measures = measure_run(
                    project,
                    task,
                    evaluator=view.spec["pins"]["evaluator"],
                    git_state=built.get("git_state"),
                    start_paths=built.get("start_paths"),
                )
                break
        except Exception as exc:  # noqa: BLE001 - the comparison pauses for a person; nothing is scored
            return {"reason": "harness_error", "index": idx, "error": f"{type(exc).__name__}"}
        rid = view.started[idx]["reservation"]
        if self.budget.state(rid) == "reserved":  # the run's cost, failed attempts included
            self.budget.settle(
                rid,
                {
                    USD: measures.llm_usd_estimated + sum(float(r["usd"]) for r in retries),
                    "wall_seconds": measures.wall_seconds + sum(float(r["wall_seconds"]) for r in retries),
                },
                actor=ACTOR,
                unknown=[USD] if measures.cost_unknown or any(r["cost_unknown"] for r in retries) else [],
            )
        view = store.fold_comparison(self.led, view.cmp_id)
        store.append(
            self.led,
            [
                (
                    view.cmp_id,
                    view.seq,
                    "run_finished",
                    {**run, "measures": measures.model_dump(mode="json"), "retries": len(retries)},
                )
            ],
        )
        return None

    def _run_usage(self, project: Path, task_id: str) -> tuple[float, float, bool]:
        """What a failed attempt's development loop charged (holds it left count in full)."""
        with Ledger(FactoryPaths(project).control_db) as led:
            used, unknown = Budget(led).usage(f"dev_loop:{task_id}")
        return round(used.get(USD, 0.0), 6), round(used.get("wall_seconds", 0.0), 3), USD in unknown

    def _has_loop(self, project: Path, task_id: str) -> bool:
        from mlops_factory.loops import store as dev_store

        db = FactoryPaths(project).control_db
        if not db.is_file():
            return False
        with Ledger(db) as led:
            return bool(dev_store.loops_for(led, task_id))

    def _build(
        self,
        view: store.ComparisonView,
        run: dict[str, Any],
        task: taskset.FactoryTask,
        arm: dict[str, Any],
        run_dir: Path,
        *,
        keep_as: str | None = None,
    ) -> store.ComparisonView:
        """A fresh project (no loop ran in it yet): files, scripted Claude, resources, then `run_built`.
        `keep_as`: a failed attempt's project and scripted Claude are kept under that suffix (audit)."""
        import shutil

        from mlops_factory.snapshot import take_snapshot

        for name in (workspace.PROJECT, "fake-claude"):
            old = run_dir / name
            if keep_as is not None and old.exists() and not (run_dir / f"{name}.{keep_as}").exists():
                old.rename(run_dir / f"{name}.{keep_as}")
        if self.basis == "scripted":
            fake = run_dir / "fake-claude"
            if fake.exists():
                shutil.rmtree(fake)
        project = workspace.build(run_dir, task)
        if self.basis == "scripted":
            workspace.fake_claude(run_dir, task)
        res = view.spec["resources"]
        fixes = 0.0 if arm["mode"] == "single_shot" else float(res["fixes"])
        limits = {"wall_seconds": float(res["wall_seconds"]), "fixes": fixes, USD: float(res[USD])}
        workspace.preset_resources(project, task.task_id, limits)
        snap = take_snapshot(project)
        files = {f["path"]: f["sha256"] for f in snap.files}
        detail = {
            "index": int(run["index"]),
            "project": project.relative_to(self.root).as_posix(),
            "start_snapshot": snap.digest,
            "files": len(files),
            "task_files": {p: files.get(p) for p in sorted(task.files)},
            "acceptance": task.acceptance_digest(),
            "limits": limits,
            "start_commit": workspace.head(project),
            "git_state": workspace.git_state(project),
            "start_paths": workspace.walk_files(project),
        }
        store.append(self.led, [(view.cmp_id, view.seq, "run_built", detail)])
        return store.fold_comparison(self.led, view.cmp_id)

    def _execute(
        self, project: Path, task: taskset.FactoryTask, arm: dict[str, Any], claude: str, model: str
    ) -> str | HarnessFailure | None:
        """Run (or resume) the run's development loop: None when it ended, a pause reason, or a
        `HarnessFailure` when the loop failed for the harness's own reason (`harness_error`, or an
        exception other than the loop's own lease/CAS errors escaping it): not an outcome to score."""
        from mlops_factory.loops import store as dev_store
        from mlops_factory.loops.dev import run_loop
        from mlops_factory.loops.prompt import plain

        db = FactoryPaths(project).control_db
        with Ledger(db) as led:
            latest = dev_store.latest(led, task.task_id)
            if latest is not None and latest.state == "waiting_human" and latest.reason in HARNESS_FAILURES:
                return HarnessFailure(plain(latest.pause_detail.get("error", latest.reason), 200))
            if latest is not None and latest.state in (*dev_store.FINAL, "waiting_human"):
                return None  # it ended before (e.g. the comparison's process died before scoring)
            if self.budget.stopped():
                return "kill_switch"
            run_budget = Budget(led)
            if run_budget.stopped():  # set by this loop's kill-switch watcher; the operator cleared ours
                run_budget.set_flag(STOP_FLAG, "0", actor=ACTOR, reason="factory kill switch cleared")
        version = taskset.HarnessVersion.model_validate(arm["harness"])
        cfg = workspace.loop_config(version, claude, model)
        done = threading.Event()
        watcher = threading.Thread(
            target=self._watch, args=(db, done), name="factory-kill-watch", daemon=True
        )
        watcher.start()
        try:
            res = run_loop(project, task.task_id, cfg)
        except dev_store.LoopError:
            raise  # another process holds or changed the run's loop: pause, never start it again
        except Exception as exc:  # noqa: BLE001 - e.g. psutil's SystemError escaping the loop's guard
            return HarnessFailure(plain(f"{type(exc).__name__}: {exc}", 200))
        finally:
            done.set()
            watcher.join()
        if res.state == "waiting_human" and res.reason in HARNESS_FAILURES:
            return HarnessFailure(plain(res.detail.get("error", res.reason), 200))
        if res.state == "stopped":
            return "kill_switch"
        if res.state in ("busy", "refused"):
            return f"run_{res.state}"
        return None

    def _watch(self, run_db: Path, done: threading.Event) -> None:
        """Hand the comparison's kill switch to the run's own loop (its ledger's stop flag)."""
        with Ledger(self.paths.control_db) as main:
            budget = Budget(main)
            while not done.wait(WATCH_SECONDS):
                if budget.stopped():
                    with Ledger(run_db) as led:
                        Budget(led).set_flag(STOP_FLAG, "1", actor=ACTOR, reason="factory kill switch")
                    return

    # ------------------------------------------------------------------------------------ completion

    def _complete(self, view: store.ComparisonView) -> None:
        items: list[tuple[str, int, str, dict[str, Any]]] = [
            (view.cmp_id, view.seq, "completed", {"runs": len(view.finished)})
        ]
        cand_id = view.spec.get("candidate")
        if cand_id:
            verdict = self._verdict(view)
            cv = store.fold_candidate(self.led, cand_id)
            items = [
                (view.cmp_id, view.seq, "completed", {"runs": len(view.finished)}),
                (view.cmp_id, view.seq, "verdict", verdict.model_dump(mode="json")),
                (
                    cand_id,
                    cv.seq,
                    "evaluated",
                    {"comparison": view.cmp_id, **verdict.model_dump(mode="json")},
                ),
            ]
        store.append(self.led, items)

    def _verdict(self, view: store.ComparisonView) -> Verdict:
        from mlops_factory.loops.factory.measures import ReportRun, reproducibility

        finished = list(view.finished.values())
        rep = reproducibility(
            [{"task": f["task"], "arm": f["arm"], "signature": f["measures"]["signature"]} for f in finished]
        )
        runs = [
            ReportRun(
                index=int(f["index"]),
                task=f["task"],
                arm=f["arm"],
                repeat=int(f["repeat"]),
                reproducible=rep.get((f["task"], f["arm"])),
                measures=RunMeasures.model_validate(f["measures"]),
            )
            for f in finished
        ]
        cand = store.fold_candidate(self.led, view.spec["candidate"]).candidate or {}
        return promotion_verdict(
            runs,
            reproduces=list(cand.get("reproduced_by", [])),
            tasks=[t["name"] for t in view.spec["tasks"]],
            repeats=int(view.spec["repeats"]),
            need=self.ts.scoring.promotion.repeats,
        )

    # ------------------------------------------------------------------------------------ status, report

    def status(self, cmp_id: str) -> dict[str, Any]:
        v = store.fold_comparison(self.led, cmp_id)
        used, unknown = self.budget.usage(f"factory_loop:{cmp_id}")
        return {
            "comparison": cmp_id,
            "state": v.state,
            "basis": v.spec["basis"],
            "split": v.spec["split"],
            "arms": [a["name"] for a in v.spec["arms"]],
            "runs": len(v.runs),
            "finished": len(v.finished),
            "paused": v.paused,
            "invalidated": v.invalidated,
            "verdict": v.verdict,
            "candidate": v.spec.get("candidate"),
            "resumes": v.resumes,
            "reports": [r["ref"] for r in v.reports],
            "usage": {k: round(x, 6) for k, x in used.items()},
            "cost_unknown": bool(unknown),
        }

    def report(self, cmp_id: str) -> tuple[FactoryReport, Path]:
        """The report of a completed comparison, re-deriving every run's measures from its records."""
        view = store.fold_comparison(self.led, cmp_id)
        if view.state != "completed":
            raise Refused([f"not_completed:{view.state}"])
        changed = taskset.changed_pins(view.spec["pins"], self.pins())
        if changed:
            raise Refused([f"pins_changed:{','.join(changed)}"])
        rederived: dict[int, RunMeasures] = {}
        for idx, f in view.finished.items():
            project = self._run_dir(cmp_id, idx) / workspace.PROJECT
            if project.is_dir() and (project / ".factory" / "control.sqlite").is_file():
                rederived[idx] = measure_run(
                    project,
                    self.ts.tasks[f["task"]],
                    evaluator=view.spec["pins"]["evaluator"],
                    git_state=view.built.get(idx, {}).get("git_state"),
                    start_paths=view.built.get(idx, {}).get("start_paths"),
                )
        verdict = Verdict.model_validate(view.verdict) if view.verdict else None
        # the time the comparison completed: the same records give the same report (content-addressed)
        as_of = datetime.fromisoformat(str(view.completed_ts).replace("Z", "+00:00")).astimezone(UTC)
        report = build_report(
            comparison=cmp_id,
            spec=view.spec,
            finished=list(view.finished.values()),
            rederived=rederived,
            verdict=verdict,
            as_of=as_of,
        )
        data = canonical_bytes(report.model_dump(mode="python"))
        digest = digest_json(report.model_dump(mode="python"))
        d = self.paths.reports / "factory_loop" / cmp_id
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"report-{digest[7:19]}.json"
        if not path.exists():
            tmp = d / f".{path.name}.{os.getpid()}.tmp"
            tmp.write_bytes(data)
            os.replace(tmp, path)
        if digest not in {r["digest"] for r in view.reports}:
            with contextlib.suppress(store.Stale):  # another process did the same
                store.append(
                    self.led,
                    [
                        (
                            cmp_id,
                            view.seq,
                            "reported",
                            {"digest": digest, "ref": path.relative_to(self.root).as_posix()},
                        )
                    ],
                )
        return report, path

    # ------------------------------------------------------------------------------------ candidates

    def propose(
        self, failure: str, base: str, *, change: dict[str, Any] | None = None, revision: int = 1
    ) -> dict[str, Any]:
        """Build a candidate from a recorded failure (`change`: a submitted change instead of the
        rule's; `revision`: a new candidate for the same change, e.g. to evaluate it again, which
        counts against the held-out bound). Refusals are recorded (codes, paths, the change's digest;
        never its contents)."""
        from mlops_factory.loops.prompt import safe

        if not 1 <= revision <= 100:
            raise Refused(["bad_revision"])
        try:
            pins = self.pins()
        except ClaudeUnavailable as exc:
            raise Refused([f"claude_unavailable:{exc}"]) from None
        try:
            cand = candidates.build(self.ts, failure, base, change=change, pins=pins, revision=revision)
        except candidates.CandidateRefused as exc:
            body = {
                "failure": safe(failure, 20),
                "base": safe(base, 64),
                "change": digest_json(change or {}),
                "revision": revision,
            }
            rid = "fcand-" + digest_json({**body, "task_set": self.ts.digest})[7:19]
            if not store.exists(self.led, rid):
                with contextlib.suppress(store.Stale):  # another process did the same
                    store.append(
                        self.led,
                        [
                            (
                                rid,
                                -1,
                                "refused",
                                {
                                    **body,
                                    "codes": exc.codes[:50],
                                    "proposer": "submitted" if change is not None else "rule",
                                    "task_set": self.ts.digest,
                                },
                            )
                        ],
                    )
            raise Refused(exc.codes) from None
        cid = cand.candidate_id
        if not store.exists(self.led, cid):
            with contextlib.suppress(store.Stale):  # another process did the same
                store.append(
                    self.led,
                    [
                        (
                            cid,
                            -1,
                            "proposed",
                            {"candidate": cand.model_dump(mode="json"), "digest": cand.content_digest()},
                        )
                    ],
                )
        return self.candidate_status(cid)

    def candidate_status(self, cand_id: str) -> dict[str, Any]:
        cv = store.fold_candidate(self.led, cand_id)
        cand = cv.candidate or {}
        return {
            "candidate": cand_id,
            "state": (
                "refused"
                if cv.refused
                else "promoted"
                if cv.promoted
                else (
                    cv.evaluations[-1]["verdict"]
                    if cv.evaluations
                    else ("evaluating" if cv.started else "proposed")
                )
            ),
            "refused": (cv.refused or {}).get("codes"),
            "derived_from": cand.get("derived_from"),
            "base": cand.get("base_digest"),
            "proposed": cand.get("proposed_digest"),
            "evaluation": cv.started[0]["comparison"] if cv.started else None,
            "evaluations": cv.evaluations,
            "promoted": cv.promoted,
        }

    def evaluate(
        self, cand_id: str, *, model: str = DEFAULT_MODEL, max_runs: int | None = None
    ) -> dict[str, Any]:
        """Compare the candidate with its base on the regression split; records the verdict.

        A candidate has one evaluation: the first call fixes its comparison (appended to the candidate
        in the same transaction as the comparison's creation) and later calls resume that comparison;
        any other spec (another model, ...) is refused. At most `promotion.max_candidates` candidates
        are evaluated on any held-out task (counted by the task's content key, so editing other files
        of the set does not reset the count)."""
        for _ in range(3):
            cv = store.fold_candidate(self.led, cand_id)
            if cv.refused or cv.candidate is None:
                raise Refused(["candidate_refused"])
            cand = candidates.Candidate.model_validate(cv.candidate)
            try:
                stale = taskset.changed_pins(cand.pins, self.pins())
            except ClaudeUnavailable as exc:
                raise Refused([f"claude_unavailable:{exc}"]) from None
            if stale:
                raise Refused([f"stale_candidate:{','.join(stale)}"])
            arms = [
                self._arm("base", "dev_loop", cand.base),
                self._arm("candidate", "dev_loop", cand.proposed),
            ]
            spec = self._spec(
                arms,
                split="regression",
                repeats=self.ts.scoring.promotion.repeats,
                model=model,
                tasks=None,
                candidate=cand_id,
            )
            cmp_id = self.comparison_id(spec)
            if cv.started:
                if cv.started[0]["comparison"] != cmp_id:
                    raise Refused([f"already_evaluated:{cv.started[0]['comparison']}"])
            else:
                used = self._evaluated_per_held_out_task()
                keys = [t["key"] for t in spec["tasks"]]
                if any(
                    len(used.get(k, set()) - {cand_id}) >= self.ts.scoring.promotion.max_candidates
                    for k in keys
                ):
                    raise Refused(["regression_set_exhausted"])
                try:
                    self._open(spec, extra=[(cand_id, cv.seq, "evaluation_started", {"comparison": cmp_id})])
                except store.Stale:
                    continue  # another process started (or refused) an evaluation meanwhile: decide again
            out = self.run(cmp_id, max_runs=max_runs)
            return {**out, "candidate_state": self.candidate_status(cand_id)["state"]}
        raise FactoryLoopError("the ledger kept changing; try again")

    def _same_change(self, cand: candidates.Candidate, cand_id: str) -> list[tuple[str, str]]:
        """Other candidates for the same failure, base and resulting configuration (any revision,
        rule-derived or submitted), with their state: `passed`, `failed`, `inconclusive`,
        `evaluating` or `proposed`. Promotion needs all of them passed or never evaluated."""
        key = candidates.change_key(cand)
        out: list[tuple[str, str]] = []
        for other in store.ids(self.led, "fcand-"):
            if other == cand_id:
                continue
            ov = store.fold_candidate(self.led, other)
            if ov.candidate is None:
                continue
            oc = candidates.Candidate.model_validate(ov.candidate)
            if candidates.change_key(oc) != key:
                continue
            if ov.evaluations:
                state = next((e["verdict"] for e in ov.evaluations if e["verdict"] != "passed"), "passed")
            elif ov.started:
                state = "evaluating"
            else:
                continue  # proposed and never evaluated: nothing to weigh
            out.append((other, state))
        return out

    def _evaluated_per_held_out_task(self) -> dict[str, set[str]]:
        """{held-out task content key: candidates whose evaluation ran it}."""
        out: dict[str, set[str]] = {}
        for cid in store.ids(self.led, "fcmp-"):
            spec = store.fold_comparison(self.led, cid).spec
            if spec.get("candidate"):
                for t in spec["tasks"]:
                    out.setdefault(t.get("key") or t["digest"], set()).add(spec["candidate"])
        return out

    def promote(self, cand_id: str, *, token: str | None, reason: str) -> dict[str, Any]:
        """A factory admin (G03 token) adopts a candidate that passed: a new harness version."""
        actor, role = authenticate_admin(self.paths, token)
        if not reason.strip():
            raise Refused(["reason_required"])
        from mlops_factory.evaluation.bundle import evaluator_digest
        from mlops_factory.loops.prompt import plain

        for _ in range(5):
            cv = store.fold_candidate(self.led, cand_id)
            if cv.promoted:
                return dict(cv.promoted)
            if cv.candidate is None:
                raise Refused(["candidate_refused"])
            cand = candidates.Candidate.model_validate(cv.candidate)
            if not cv.started:
                raise Refused(["not_evaluated"])
            # every evaluation of the candidate counts: any that is not complete and passed blocks it
            evaluated = {e["comparison"]: e for e in cv.evaluations}
            for started in cv.started:
                if started["comparison"] not in evaluated:
                    raise Refused([f"evaluation_incomplete:{started['comparison']}"])
            verdicts = [e["verdict"] for e in cv.evaluations]
            if any(v != "passed" for v in verdicts):
                raise Refused([f"not_passed:{','.join(verdicts)}"])
            siblings = self._same_change(cand, cand_id)
            blocking = [f"revision_not_passed:{sid}:{state}" for sid, state in siblings if state != "passed"]
            ev = cv.evaluations[-1]
            cmp_view = store.fold_comparison(self.led, ev["comparison"])
            try:
                stale = taskset.changed_pins(cmp_view.spec["pins"], self.pins())
            except ClaudeUnavailable as exc:
                raise Refused([f"claude_unavailable:{exc}"]) from None
            if stale:
                raise Refused([f"stale_evidence:{','.join(stale)}"])
            report, path = self.report(ev["comparison"])
            if report.inconsistent:
                blocking.append(f"inconsistent_runs:{','.join(map(str, report.inconsistent))}")
            if report.underived:
                blocking.append(f"underived_runs:{','.join(map(str, report.underived))}")
            if blocking:
                raise Refused(blocking)
            basis = cmp_view.spec["basis"]
            reg = store.fold_registry(self.led, basis)
            if reg.current is not None and reg.current["harness_digest"] != cand.base_digest:
                raise Refused(["base_not_current"])
            at = self.led.now()
            common = {
                "candidate": cand_id,
                "comparison": ev["comparison"],
                "report": digest_json(report.model_dump(mode="python")),
                "report_ref": path.relative_to(self.root).as_posix(),
                "failure": cand.derived_from.failure,
                "evaluations": [
                    {"comparison": e["comparison"], "verdict": e["verdict"], "reasons": e.get("reasons", [])}
                    for e in cv.evaluations
                ],
                "revisions": [{"candidate": sid, "state": state} for sid, state in siblings],
                "basis": basis,
                "by": actor,
                "role": role,
                "reason": plain(reason, 300),
                "at": at,
                "product_evaluator": evaluator_digest(),
            }
            versions: list[dict[str, Any]] = []
            n = len(reg.versions)
            if reg.current is None:
                versions.append(
                    {
                        "version": 1,
                        "name": cand.base.name,
                        "harness": cand.base.model_dump(mode="json"),
                        "harness_digest": cand.base_digest,
                        "origin": "base_of_first_promotion",
                        "previous": None,
                        **common,
                    }
                )
                n = 1
            versions.append(
                {
                    "version": n + 1,
                    "name": cand.proposed.name,
                    "harness": cand.proposed.model_dump(mode="json"),
                    "harness_digest": cand.proposed_digest,
                    "origin": "promoted_candidate",
                    "previous": cand.base_digest,
                    **common,
                }
            )
            items: list[tuple[str, int, str, dict[str, Any]]] = [
                (store.registry_id(basis), reg.seq if reg.seq else -1, "version", v) for v in versions
            ]
            items.append((cand_id, cv.seq, "promoted", {**versions[-1], "harness": None}))
            try:
                store.append(self.led, items, actor=f"human:{actor}")
            except store.Stale:
                continue
            return {**versions[-1], "harness": None}
        raise FactoryLoopError("the ledger kept changing; try again")

    def versions(self, basis: str | None = None) -> list[dict[str, Any]]:
        """The adopted harness versions, per basis (a scripted-basis version is never current for a
        real-basis decision)."""
        keys = ("version", "name", "harness_digest", "origin", "candidate", "failure", "basis", "by", "at")
        out = []
        for b in (basis,) if basis else ("scripted", "real"):
            out += [{k: v.get(k) for k in keys} for v in store.fold_registry(self.led, b).versions]
        return out


def authenticate_admin(paths: FactoryPaths, token: str | None) -> tuple[str, str]:
    """The factory admin behind a G03 token. Refused: calls from inside a Claude session, no or an
    unknown token, any other role, and the loops' own actor names (self-approval)."""
    from mlops_factory.approval.tokens import identify, load_token_hashes
    from mlops_factory.contracts.base import Role
    from mlops_factory.loops.refusals import ENV_REFUSALS

    for var, value in ENV_REFUSALS:
        if os.environ.get(var) == value:
            raise Refused([f"inside_claude_session:{var}"])
    who = identify(token, load_token_hashes(paths))
    if who is None:
        raise Refused(["unauthenticated"])
    actor, role = who
    if role != Role.factory_admin:
        raise Refused([f"role_not_allowed:{role.value}"])
    if actor.strip() in NON_HUMAN_ACTORS:
        raise Refused(["self_approval"])
    return actor, role.value


__all__ = ["DEFAULT_MODEL", "FactoryLoop", "Refused", "authenticate_admin", "parse_arm"]
