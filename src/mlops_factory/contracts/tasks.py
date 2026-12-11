"""Task definition model: tasks/<ID>.yaml (docs/dev/plan/task-contract.md)."""

from __future__ import annotations

from typing import Annotated, Literal, get_args

from pydantic import Field, StringConstraints, model_validator

from mlops_factory.contracts.base import Digest, FactoryModel, NonEmptyStr, NonNegFloat, PosInt, Role

TaskId = Annotated[str, StringConstraints(pattern=r"^[A-Z][0-9]{2}$")]
TaskStatus = Literal["todo", "in_progress", "waiting_human", "blocked", "done"]
# feature: develops something and is verified with the tests relevant to it only (ADR-0033).
# regression: runs the whole offline suite at a milestone boundary; no feature task depends on it.
TaskKind = Literal["feature", "regression"]
# Repo-wide commands belong to regression tasks: in a feature task, an unrelated failure anywhere in
# the repository would block the task (ADR-0033).
REPO_WIDE_FACTORY_COMMANDS = ("check",)

# Tests that call a real coding agent (cost and sending source to a provider: ADR-0080, G06). They run
# only when a `-m` expression names them (tests/conftest.py deselects them otherwise, whatever else the
# expression says), never in `make test`, `factory check`, a task's verification or the dev loop checks.
REAL_AGENT_MARKERS = ("real_claude", "real_codex", "real_opencode")
# Every explicit-only marker: real agents, the real network, Docker containers (ADR-0058, ADR-0059).
EXPLICIT_ONLY_MARKERS = ("network", *REAL_AGENT_MARKERS, "isolated")
# The offline selection every entry point passes to pytest (G06: one definition instead of five copies).
OFFLINE_MARKER_EXPR = " and ".join(f"not {m}" for m in EXPLICIT_ONLY_MARKERS)


class Scenario(FactoryModel):
    id: Annotated[str, StringConstraints(pattern=r"^[A-Z][0-9]{2}-S[0-9]{1,2}$")]
    description: NonEmptyStr
    # pytest node-id prefixes ("tests/x.py::test_y" or "tests/x.py"); every
    # matching test must pass and at least one must run, else the scenario fails.
    checks: Annotated[list[NonEmptyStr], Field(min_length=1)]


FORBIDDEN_PYTEST_ARGS = (
    "--deselect",
    "-k",
    "--ignore",
    "--ignore-glob",
    "-m",
    "--lf",
    "--last-failed",
    "--sw",
    "--stepwise",
    "--co",
    "--collect-only",
    "-p",
    "-c",
    "--rootdir",
    "-o",
    "--override-ini",
    "--noconftest",
    "--confcutdir",
    "--runxfail",
    "-x",
    "--exitfirst",
    "--maxfail",
)


# The forbidden one-letter options, and the one-letter options that take a value (what follows them in the
# same argument is the value, not more options). pytest parses `-mreal_codex` as `-m real_codex` and `-qm x`
# as `-q -m x`, so the attached and clustered forms are refused too (G06 review: `-mreal_codex` passed).
_FORBIDDEN_SHORT = frozenset(a[1] for a in FORBIDDEN_PYTEST_ARGS if len(a) == 2 and a[0] == "-")
_VALUE_SHORT = frozenset("nWr")


def _forbidden_short_option(arg: str) -> bool:
    if not arg.startswith("-") or arg.startswith("--") or len(arg) < 2:
        return False
    for ch in arg[1:]:
        if ch in _FORBIDDEN_SHORT:
            return True
        if ch in _VALUE_SHORT or not ch.isalpha():
            return False
    return False


class VerifyCommand(FactoryModel):
    name: NonEmptyStr
    kind: Literal["pytest", "ruff", "mypy", "factory"]
    args: list[NonEmptyStr] = []
    # pytest only: run the tests carrying these explicit-only markers instead of excluding them.
    # Only `isolated` (Docker containers, Q02/ADR-0059) may be selected; `real_claude` (cost) and
    # `network` can never be selected by a task's verification.
    explicit_markers: list[Literal["isolated"]] = []

    @model_validator(mode="after")
    def _no_deselection(self) -> VerifyCommand:
        """A task cannot quietly drop tests from its own verification (review fix)."""
        if self.kind == "pytest":
            for a in self.args:
                if a.split("=", 1)[0] in FORBIDDEN_PYTEST_ARGS or _forbidden_short_option(a):
                    raise ValueError(f"pytest argument {a!r} is not allowed in verify commands")
        elif self.explicit_markers:
            raise ValueError("explicit_markers apply to pytest commands only")
        return self


class TaskBudget(FactoryModel):
    max_minutes: NonNegFloat = 15
    max_fixes: PosInt = 3
    max_llm_usd_estimated: NonNegFloat = 2.0


# The one list of milestones (ADR-0089). The schema (`factory schema export`), the v1 guard and the
# coverage report read it; adding a milestone changes this alias and the generated schema only.
Milestone = Literal[
    "M0",
    "M1",
    "M2",
    "M3",
    "M4",
    "M5",
    "M6",
    "M7",
    "M8",
    "M9",
    "M10",
    "M11",
    "M12",
    "M13",
    "M14",
    "M15",
    "M16",
    "M17",
    "M18",
    "M19",
    "M20",
    "M21",
    "M22",
    "M23",
]
MILESTONES: tuple[str, ...] = get_args(Milestone)


class TaskSpec(FactoryModel):
    schema_version: Literal["factory.task/v1"]
    id: TaskId
    title: NonEmptyStr
    milestone: Milestone
    depends_on: list[TaskId]
    status: TaskStatus
    kind: TaskKind = "feature"
    owner_role: Role
    allowed_paths: list[NonEmptyStr]
    inputs: list[NonEmptyStr]
    outputs: Annotated[list[NonEmptyStr], Field(min_length=1)]
    acceptance_scenarios: Annotated[list[Scenario], Field(min_length=1)]
    verify_commands: Annotated[list[VerifyCommand], Field(min_length=1)]
    budget: TaskBudget = TaskBudget()
    protected_digests: dict[NonEmptyStr, Digest] = {}
    evidence_refs: list[NonEmptyStr] = []
    notes: list[NonEmptyStr] = []

    @model_validator(mode="after")
    def _consistency(self) -> TaskSpec:
        if self.id in self.depends_on:
            raise ValueError("task depends on itself")
        if self.status == "done" and not self.evidence_refs:
            raise ValueError("a done task must reference evidence")
        if self.kind == "feature":
            if not self.allowed_paths:
                raise ValueError("a feature task must name the paths it may change")
            for cmd in self.verify_commands:
                if cmd.kind == "factory" and cmd.args and cmd.args[0] in REPO_WIDE_FACTORY_COMMANDS:
                    raise ValueError(
                        f"verify command {cmd.name!r} is repo-wide (factory {cmd.args[0]}): "
                        "it belongs to a regression task (ADR-0033)"
                    )
        ids = [s.id for s in self.acceptance_scenarios]
        if len(ids) != len(set(ids)) or any(not i.startswith(self.id + "-") for i in ids):
            raise ValueError("scenario ids must be unique and prefixed with the task id")
        return self
