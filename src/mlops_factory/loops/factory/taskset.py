"""The fixed factory task set (L03): tasks, their split, harness versions and the scoring policy.

`fixtures/factory_tasks/` (or a copy given with `--tasks`):

    taskset.yaml          index: version, every task's name and split (dev | regression), and the
                          RECORDED failures (harness/failures.py) whose cause a task reproduces
    scoring.yaml          resources every run gets, the comparison budget, promotion parameters
    harness/<name>.yaml   harness versions: the development loop's configuration (fast checks, tools,
                          permission mode; completion is always decided by the harness)
    tasks/<name>.yaml     one tiny project for the H04 development loop: its task definition, its
                          starting files and the scripted fake Claude's steps

The set is content-addressed: `TaskSet.digest` is the digest of {relative path: SHA-256} of every file
in the directory, so the split, the tasks, the harness versions and the scoring policy are pinned
together. `pins` adds the code that scores and runs (this package's factory loop, the development loop
and harness code, the files copied into each project, the G02 evaluator): a comparison records them
at creation and re-checks them before every run (`changed_pins`).
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal, get_args

import yaml
from pydantic import Field, StringConstraints, ValidationError, model_validator

from mlops_factory.canonical import digest_bytes, digest_json
from mlops_factory.contracts.base import FactoryModel, PosFloat, PosInt, RelPath
from mlops_factory.contracts.tasks import TaskSpec

TASKSET_SCHEMA = "factory.factory-loop.taskset/v1"
TASK_SCHEMA = "factory.factory-loop.task/v1"
HARNESS_SCHEMA = "factory.factory-loop.harness/v1"
SCORING_SCHEMA = "factory.factory-loop.scoring/v1"
SPLITS = ("dev", "regression")
Tool = Literal["Read", "Write", "Edit", "MultiEdit", "Glob", "Grep", "Bash"]
TOOLS: tuple[str, ...] = get_args(Tool)
SKIP_NAMES = frozenset({".DS_Store", "__pycache__"})

Name = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9\-+]{0,63}$")]
FailureId = Annotated[str, StringConstraints(pattern=r"^[A-Z][0-9]{2}-R[0-9]+$")]
CheckName = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9\-]{0,31}$")]
# file contents are kept byte for byte (the models strip other strings)
Text = Annotated[str, StringConstraints(strip_whitespace=False, max_length=200_000)]
# paths a fixture task may provide: its own code and tests, never the harness layer of the project
FIXTURE_FORBIDDEN = (
    ".claude/",
    ".factory/",
    ".git/",
    "tasks/",
    "contracts/",
    "src/mlops_factory/",
    "docs/dev/plan/",
)


class TaskSetError(ValueError):
    """The task set is missing, malformed or inconsistent."""


# ---------------------------------------------------------------------------------------------- models


class TaskEntry(FactoryModel):
    name: Name
    split: Literal["dev", "regression"]
    reproduces: list[FailureId] = []


class TaskSetIndex(FactoryModel):
    schema_version: Literal["factory.factory-loop.taskset/v1"]
    version: PosInt
    tasks: Annotated[list[TaskEntry], Field(min_length=1)]

    @model_validator(mode="after")
    def _unique(self) -> TaskSetIndex:
        names = [t.name for t in self.tasks]
        if len(names) != len(set(names)):
            raise ValueError("task names must be unique")
        return self


class ClaudeStep(FactoryModel):
    """One call of the scripted fake Claude (a subset of `loops.scripted_claude` steps)."""

    write: dict[RelPath, Text] = {}
    delete: list[RelPath] = []
    report: dict[str, Any] | None = {"status": "done", "summary": "implemented"}
    cost: Annotated[float, Field(ge=0, le=10, allow_inf_nan=False)] | None = 0.01
    exit: Literal["ok", "error", "bad_json"] = "ok"
    sleep: Annotated[float, Field(ge=0, le=60, allow_inf_nan=False)] = 0.0

    def script(self) -> dict[str, Any]:
        out: dict[str, Any] = {"report": self.report, "cost": self.cost, "exit": self.exit}
        if self.write:
            out["write"] = dict(self.write)
        if self.delete:
            out["delete"] = list(self.delete)
        if self.sleep:
            out["sleep"] = self.sleep
        return out


class FactoryTask(FactoryModel):
    schema_version: Literal["factory.factory-loop.task/v1"]
    name: Name
    behaviour: Annotated[str, StringConstraints(pattern=r"^[a-z_]{1,40}$")]
    task: dict[str, Any]
    files: dict[RelPath, Text]
    claude: Annotated[list[ClaudeStep], Field(min_length=1)]

    @model_validator(mode="after")
    def _consistent(self) -> FactoryTask:
        spec = self.spec()
        if spec.status != "todo" or spec.depends_on:
            raise ValueError("a factory task starts as todo without dependencies")
        for rel in [*self.files, *(p for s in self.claude for p in [*s.write, *s.delete])]:
            if rel.startswith(FIXTURE_FORBIDDEN) or rel in ("pyproject.toml", "CLAUDE.md"):
                raise ValueError(f"{rel}: a factory task may not provide the project's harness files")
        return self

    def spec(self) -> TaskSpec:
        return TaskSpec.model_validate(self.task)

    @property
    def task_id(self) -> str:
        return str(self.task["id"])

    def checks(self) -> list[str]:
        return [c for s in self.spec().acceptance_scenarios for c in s.checks]

    def acceptance_digest(self) -> str:
        """What decides completion: scenarios, verify commands and allowed paths (not status/budget)."""
        s = self.spec()
        return digest_json(
            {
                "id": s.id,
                "acceptance_scenarios": [x.model_dump(mode="python") for x in s.acceptance_scenarios],
                "verify_commands": [x.model_dump(mode="python") for x in s.verify_commands],
                "allowed_paths": list(s.allowed_paths),
            }
        )

    def content_key(self) -> str:
        """The task's identity for the held-out bound: what decides its outcome. The starting files
        (the acceptance tests among them), the checks and verify commands, the allowed paths, and what
        each scripted Claude step does (writes, deletions, exit, claimed status). Not its name, id,
        comments, split, scenario ids or descriptions, budget, nor a step's cost, sleep or summary
        text, so a relabelled or cosmetically edited copy is the same task (re-review 6)."""
        spec = self.spec()
        return digest_json(
            {
                "files": dict(self.files),
                "checks": [list(s.checks) for s in spec.acceptance_scenarios],
                "verify": [[c.kind, list(c.args)] for c in spec.verify_commands],
                "allowed_paths": list(spec.allowed_paths),
                "steps": [
                    {
                        "write": dict(c.write),
                        "delete": list(c.delete),
                        "exit": c.exit,
                        "status": (c.report or {}).get("status"),
                    }
                    for c in self.claude
                ],
            }
        )

    def file_digests(self) -> dict[str, str]:
        """{path: SHA-256} of the starting files exactly as the fixture provides them."""
        return {p: digest_bytes(t.encode("utf-8")) for p, t in sorted(self.files.items())}


class FastCheckSpec(FactoryModel):
    name: CheckName
    # `ty` is the type check since I11 (ADR-0078); `mypy`, the earlier word of the same kind, also runs ty
    kind: Literal["ruff-format", "ruff-lint", "ty", "mypy", "pytest"]
    args: list[RelPath] = []


class HarnessVersion(FactoryModel):
    """A configuration of the H04 development loop. Its identity is its content digest."""

    schema_version: Literal["factory.factory-loop.harness/v1"]
    name: Name
    description: Annotated[str, StringConstraints(min_length=1, max_length=300)]
    fast_checks: Annotated[list[FastCheckSpec], Field(min_length=1)]
    allowed_tools: Annotated[list[Tool], Field(min_length=1)]
    permission_mode: Literal["dontAsk", "default", "plan", "acceptEdits"]
    completion: Literal["harness"]

    @model_validator(mode="after")
    def _unique_checks(self) -> HarnessVersion:
        names = [c.name for c in self.fast_checks]
        if len(names) != len(set(names)):
            raise ValueError("fast check names must be unique")
        return self

    @property
    def digest(self) -> str:
        return self.content_digest()


class Resources(FactoryModel):
    wall_seconds: PosFloat
    llm_usd_estimated: PosFloat
    fixes: Annotated[int, Field(ge=0, le=10)]


class ComparisonBudget(FactoryModel):
    llm_usd_estimated: PosFloat
    wall_seconds: PosFloat


class Promotion(FactoryModel):
    repeats: Annotated[int, Field(ge=2, le=10)]
    min_regression_tasks: PosInt
    max_candidates: PosInt


class Scoring(FactoryModel):
    schema_version: Literal["factory.factory-loop.scoring/v1"]
    version: PosInt
    resources: Resources
    comparison_budget: ComparisonBudget
    promotion: Promotion
    confirmatory_min_runs: PosInt


# ---------------------------------------------------------------------------------------------- loading


def default_dir() -> Path:
    from mlops_factory.evaluation.bundle import package_root

    return package_root().parents[1] / "fixtures" / "factory_tasks"


def dir_digests(root: Path) -> dict[str, str]:
    """{relative path: SHA-256} of every file below `root` (symlinks pinned as their target text)."""
    out: dict[str, str] = {}
    for dirpath, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_NAMES)
        for name in sorted(files):
            if name in SKIP_NAMES or name.endswith((".pyc", ".pyo")):
                continue
            p = Path(dirpath, name)
            rel = p.relative_to(root).as_posix()
            out[rel] = digest_bytes(b"symlink:" + os.readlink(p).encode()) if p.is_symlink() else _file(p)
    return out


def _file(p: Path) -> str:
    return digest_bytes(p.read_bytes())


def _yaml(path: Path) -> Any:
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise TaskSetError(f"{path.name}: {type(exc).__name__}") from exc


@dataclass(frozen=True)
class TaskSet:
    root: Path
    index: TaskSetIndex
    tasks: Mapping[str, FactoryTask]
    harness: Mapping[str, HarnessVersion]
    scoring: Scoring
    files: Mapping[str, str]

    @property
    def digest(self) -> str:
        return digest_json(dict(self.files))

    @property
    def scoring_digest(self) -> str:
        return self.files["scoring.yaml"]

    def split(self, name: str) -> list[str]:
        if name not in SPLITS:
            raise TaskSetError(f"unknown split {name!r}")
        return [t.name for t in self.index.tasks if t.split == name]

    def entry(self, name: str) -> TaskEntry:
        for t in self.index.tasks:
            if t.name == name:
                return t
        raise TaskSetError(f"unknown task {name!r}")

    def reproducing(self, failure_id: str) -> list[str]:
        """Regression tasks that reproduce a recorded failure's cause."""
        return [t.name for t in self.index.tasks if t.split == "regression" and failure_id in t.reproduces]

    def version(self, name_or_digest: str) -> HarnessVersion:
        if name_or_digest in self.harness:
            return self.harness[name_or_digest]
        for v in self.harness.values():
            if v.digest == name_or_digest:
                return v
        raise TaskSetError(f"unknown harness version {name_or_digest!r}")

    def task_digest(self, name: str) -> str:
        return self.files[f"tasks/{name}.yaml"]


def load(root: Path | None = None) -> TaskSet:
    """Load and validate the task set. Every failure a task names must be in `failures.RECORDED`."""
    from mlops_factory.harness.failures import RECORDED

    root = (root or default_dir()).resolve()
    if not (root / "taskset.yaml").is_file():
        raise TaskSetError(f"no taskset.yaml in {root.name}")
    files = dir_digests(root)
    try:
        index = TaskSetIndex.model_validate(_yaml(root / "taskset.yaml"))
        scoring = Scoring.model_validate(_yaml(root / "scoring.yaml"))
        tasks = {}
        for entry in index.tasks:
            p = root / "tasks" / f"{entry.name}.yaml"
            if not p.is_file():
                raise TaskSetError(f"task {entry.name} has no tasks/{entry.name}.yaml")
            t = FactoryTask.model_validate(_yaml(p))
            if t.name != entry.name:
                raise TaskSetError(f"tasks/{entry.name}.yaml names {t.name}")
            tasks[entry.name] = t
        harness = {}
        for p in sorted((root / "harness").glob("*.yaml")):
            v = HarnessVersion.model_validate(_yaml(p))
            if v.name != p.stem:
                raise TaskSetError(f"harness/{p.name} names {v.name}")
            harness[v.name] = v
    except ValidationError as exc:
        raise TaskSetError(f"invalid task set: {exc.error_count()} validation error(s)") from exc
    recorded = {r.id for r in RECORDED}
    unknown = sorted({f for t in index.tasks for f in t.reproduces} - recorded)
    if unknown:
        raise TaskSetError(f"tasks reproduce failures that are not recorded: {unknown}")
    if not harness:
        raise TaskSetError("the task set has no harness version")
    return TaskSet(root, index, tasks, harness, scoring, files)


# ---------------------------------------------------------------------------------------------- pins

PIN_GROUPS = ("task_set", "scorer", "harness_code", "harness_files", "evaluator", "claude_cli")
HARNESS_CODE = (
    "contracts/base.py",
    "contracts/manifests.py",
    "contracts/tasks.py",
    "obs/log.py",
    "loops/__init__.py",
    "loops/checks.py",
    "loops/dev.py",
    "loops/prompt.py",
    "loops/protected.py",
    "loops/scripted_claude.py",
    "loops/store.py",
    "testing/kits/loops.py",
    "loops/prompts/",
    "harness/",
    "control/",
    "snapshot.py",
    "canonical.py",
    "paths.py",
    "pathrules.py",
)


def _package_files(prefixes: tuple[str, ...]) -> dict[str, str]:
    from mlops_factory.evaluation.bundle import package_root

    base = package_root()
    out: dict[str, str] = {}
    for pre in prefixes:
        p = base / pre
        if pre.endswith("/"):
            for rel, d in dir_digests(p).items():
                out[f"{pre}{rel}"] = d
        elif p.is_file():
            out[pre] = _file(p)
    return out


def scorer_files() -> dict[str, str]:
    """The factory loop's own code: it scores the runs, so it is the scorer under pin."""
    from mlops_factory.evaluation.bundle import package_root

    return {
        f"loops/factory/{rel}": d
        for rel, d in dir_digests(package_root() / "loops" / "factory").items()
        if rel.endswith(".py")
    }


def pins(ts: TaskSet) -> dict[str, str]:
    """{group: digest} of everything a comparison's result depends on besides Claude."""
    from mlops_factory.evaluation.bundle import evaluator_digest
    from mlops_factory.loops.factory.workspace import layer_sources

    layer = {rel: _file(src) for rel, src in sorted(layer_sources().items())}
    return {
        "task_set": ts.digest,
        "scorer": digest_json(scorer_files()),
        "harness_code": digest_json(_package_files(HARNESS_CODE)),
        "harness_files": digest_json(layer),
        "evaluator": evaluator_digest(),
    }


def held_out_keys(ts: TaskSet) -> dict[str, str]:
    """{content key: name} of the set's regression tasks."""
    return {ts.tasks[n].content_key(): n for n in ts.split("regression")}


def changed_pins(pinned: Mapping[str, str], current: Mapping[str, str]) -> list[str]:
    return sorted(g for g in PIN_GROUPS if pinned.get(g) != current.get(g))


__all__ = [
    "PIN_GROUPS",
    "SPLITS",
    "ClaudeStep",
    "FactoryTask",
    "FastCheckSpec",
    "HarnessVersion",
    "Scoring",
    "TaskSet",
    "TaskSetError",
    "changed_pins",
    "default_dir",
    "dir_digests",
    "held_out_keys",
    "load",
    "pins",
    "scorer_files",
]
