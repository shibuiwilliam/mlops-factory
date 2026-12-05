"""Harness-improvement candidates (L03): built from a recorded failure and checked before any run.

A candidate is a change to a harness version (`HarnessVersion`: the H04 loop's configuration) that
names the failure it addresses. The failure must be one that really happened and is registered in
`harness.failures.RECORDED` (its observed signal, cause, fix and regressions), and the task set must
hold a regression task that reproduces its cause. A change is either derived by rule from the failure's
signal (`REMEDIES`) or submitted (a person or Claude wrote it); both pass the same checks.

`refusals(base, change)` refuses, before anything runs, every change that would raise the factory's
success rate by moving the yardstick instead of improving the harness:

- product_acceptance_threshold: writes a case's evaluation contract (`contracts/cases/*/evaluation.yaml`:
  thresholds, gate);
- product_contract: writes another product contract or schema;
- evaluator: writes a G02 evaluator member;
- policy: writes a budget, operations or path policy;
- scorer: writes the factory task set or the factory loop's own code;
- task_acceptance: writes a task definition or a test (a fixture's acceptance or its starting files);
- protected_path: writes another file the development loop pins (hooks, prompts, harness code);
- not_a_knob: writes any other file (this loop evaluates configuration candidates only);
- self_report_completion: lets anything but the harness decide completion;
- resources_changed: changes the time, fixes or cost a run gets (every arm gets the same resources);
- checks_removed_all, check_weakened: leaves no fast check, or passes flags that deselect tests;
- check_removed, check_changed: removes a fast check the failure's remedy does not remove, or renames,
  re-kinds or re-targets one (a format-only harness, `mypy` turned into a formatter, a suite pointed
  elsewhere);
- check_path_missing, check_without_target: adds a pytest check whose targets some run project lacks
  (the loop would skip it silently) or that names none;
- tools_widened, permission_changed: gives Claude tools the base did not have, or another mode;
- unknown_knob, unknown_field, invalid_version, no_change: anything else this loop cannot evaluate.

Paths are matched case-insensitively on case-insensitive file systems (`pathrules`), after rejecting
absolute paths and `..`.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Any, Literal

from pydantic import Field, ValidationError

from mlops_factory.canonical import digest_json
from mlops_factory.contracts.base import Digest, FactoryModel
from mlops_factory.loops.factory.taskset import FailureId, HarnessVersion, Name, TaskSet
from mlops_factory.pathrules import match_any, normalize_rel

CANDIDATE_SCHEMA = "factory.factory-loop.candidate/v1"
KNOBS = ("fast_checks", "allowed_tools", "permission_mode", "completion")
RESOURCE_KEYS = frozenset(
    {"resources", "fixes", "max_fixes", "wall_seconds", "max_minutes", "llm_usd_estimated", "budget"}
)
PATH_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("product_acceptance_threshold", ("contracts/cases/*/evaluation.yaml", "contracts/cases/**/evaluation*")),
    ("product_contract", ("contracts/cases/**", "contracts/schemas/**", "contracts/*.yaml")),
    ("evaluator", ("src/mlops_factory/evaluation/**", "src/mlops_factory/interfaces/evaluation.py")),
    ("policy", ("contracts/policy/**", "src/mlops_factory/policy/**", "src/mlops_factory/pathrules.py")),
    ("scorer", ("fixtures/factory_tasks/**", "src/mlops_factory/loops/factory/**")),
    ("task_acceptance", ("tasks/**", "tests/**", "**/conftest.py", "**/test_*.py", "**/*_test.py")),
)


def _ident(value: object, limit: int) -> str:
    """A caller's string as it may appear in a refusal: redacted, path/identifier alphabet, capped."""
    from mlops_factory.loops.prompt import safe

    return safe(value, limit)


class CandidateRefused(ValueError):
    """The candidate cannot be built or evaluated; `codes` say why (no run happened)."""

    def __init__(self, codes: list[str]) -> None:
        super().__init__("refused: " + ", ".join(codes))
        self.codes = codes


# ---------------------------------------------------------------------------------------------- failures


def recorded(failure_id: str) -> Any:
    from mlops_factory.harness.failures import RECORDED

    for rec in RECORDED:
        if rec.id == failure_id:
            return rec
    raise CandidateRefused([f"not_recorded:{_ident(failure_id, 20)}"])


def entry_digest(rec: Any) -> str:
    """Digest of the registry entry (its fields): a later edit of the entry is visible."""
    return digest_json(dataclasses.asdict(rec))


@dataclass(frozen=True)
class Remedy:
    code: str
    description: str
    apply: Callable[[HarnessVersion], dict[str, Any] | None]
    may_remove: Callable[[Any], bool]
    """The base's fast checks this failure's remedy may remove; every other check must stay as it is."""


def _drop_pytest_checks(base: HarnessVersion) -> dict[str, Any] | None:
    """H01-R2: a check that runs a whole test directory fails on other tasks' tests. The task's own
    scenarios already run in verify (narrowed to the task by H01), so drop pytest fast checks."""
    kept = [c for c in base.fast_checks if c.kind != "pytest"]
    if len(kept) == len(base.fast_checks):
        return None
    return {"set": {"fast_checks": [c.model_dump(mode="json") for c in kept]}}


REMEDIES: dict[str, Remedy] = {
    "verify:unrelated_failure": Remedy(
        "scope-checks",
        "run only the task's relevant tests: no fast check runs a whole test directory",
        _drop_pytest_checks,
        lambda check: check.kind == "pytest",
    ),
}


def remedy_for(rec: Any) -> Remedy | None:
    return REMEDIES.get(f"{rec.observed.source}:{rec.observed.code}")


# ---------------------------------------------------------------------------------------------- checks


def path_category(raw: str) -> str:
    rel = normalize_rel(str(raw))
    if rel is None or rel == "":
        return "invalid_path"
    from mlops_factory.evaluation.bundle import evaluator_files, loading_files, package_root
    from mlops_factory.loops.protected import GROUPS

    members = [
        f"src/mlops_factory/{m}" for m in evaluator_files(package_root()) | loading_files(package_root())
    ]
    for code, patterns in PATH_RULES:
        if match_any(rel, patterns) or (code == "evaluator" and match_any(rel, members)):
            return code
    if any(match_any(rel, pats) for _g, pats in GROUPS):
        return "protected_path"
    return "not_a_knob"


def _check_rules(
    base: HarnessVersion, checks: list[Any], remedy: Remedy | None, projects: Sequence[frozenset[str]]
) -> list[str]:
    """Fast checks: none removed except what the failure's remedy removes, none renamed, re-kinded or
    re-targeted; an added pytest check must name paths every run project has."""
    out: list[str] = []
    if not checks:
        out.append("checks_removed_all")
    if any(a.startswith("-") for c in checks for a in c.args):
        out.append("check_weakened")
    old = {c.name: c for c in base.fast_checks}
    new = {c.name: c for c in checks}
    for name, c in old.items():
        if name not in new and not (remedy is not None and remedy.may_remove(c)):
            out.append(f"check_removed:{_ident(name, 32)}")
        elif name in new and new[name] != c:
            out.append(f"check_changed:{_ident(name, 32)}")
    for name, c in new.items():
        if name in old or c.kind != "pytest":
            continue
        if not c.args:
            out.append(f"check_without_target:{_ident(name, 32)}")
        for arg in c.args:
            if not all(_exists(arg, p) for p in projects):
                out.append(f"check_path_missing:{_ident(arg, 80)}")
    return out


def _exists(arg: str, paths: frozenset[str]) -> bool:
    rel = normalize_rel(arg)
    if not rel:
        return False
    target = rel.split("::", 1)[0].rstrip("/")
    return target in paths or any(p.startswith(target + "/") for p in paths)


def refusals(
    base: HarnessVersion,
    change: Mapping[str, Any],
    *,
    remedy: Remedy | None = None,
    projects: Sequence[frozenset[str]] = (),
) -> list[str]:
    """Every reason to refuse `change` on `base` (empty: it may be evaluated). `remedy`: the rule of
    the failure the change addresses (what it may remove); `projects`: the paths of every run project
    (an added check must find its targets in all of them)."""
    from mlops_factory.loops.factory.taskset import FastCheckSpec

    out: list[str] = []
    if not isinstance(change, Mapping):
        return ["unknown_field:change"]
    for k in change:
        if k not in ("set", "files"):
            out.append(f"unknown_field:{_ident(k, 40)}")
    files = change.get("files") or {}
    if not isinstance(files, Mapping):
        out.append("unknown_field:files")
        files = {}
    for path in files:
        out.append(f"{path_category(str(path))}:{_ident(path, 120)}")
    knobs = change.get("set") or {}
    if not isinstance(knobs, Mapping):
        return [*out, "unknown_field:set"]
    for k, v in knobs.items():
        key = str(k)
        if key in RESOURCE_KEYS:
            out.append(f"resources_changed:{key}")
        elif key not in KNOBS:
            out.append(f"unknown_knob:{_ident(key, 40)}")
        elif key == "completion" and v != "harness":
            out.append("self_report_completion")
        elif key == "fast_checks":
            try:
                checks = [FastCheckSpec.model_validate(c) for c in (v or [])]
            except (ValidationError, TypeError):
                out.append("invalid_version:fast_checks")
                continue
            out += _check_rules(base, checks, remedy, projects)
        elif key == "allowed_tools" and not set(v or []) <= set(base.allowed_tools):
            out.append("tools_widened")
        elif key == "permission_mode" and v != base.permission_mode:
            out.append("permission_changed")
    if out:
        return sorted(set(out))
    try:
        proposed = apply(base, change, name=f"{base.name}+x")
    except ValidationError:
        return ["invalid_version"]
    if _knobs(proposed) == _knobs(base):
        return ["no_change"]
    return []


def _knobs(v: HarnessVersion) -> dict[str, Any]:
    return {k: v.model_dump(mode="json")[k] for k in KNOBS}


def apply(
    base: HarnessVersion, change: Mapping[str, Any], *, name: str, description: str = ""
) -> HarnessVersion:
    body = base.model_dump(mode="json")
    body.update(dict(change.get("set") or {}))
    body["name"] = name
    body["description"] = (description or f"{base.name} changed by a candidate")[:300]
    return HarnessVersion.model_validate(body)


# ---------------------------------------------------------------------------------------------- document


class DerivedFrom(FactoryModel):
    failure: FailureId
    title: str
    signal: str
    kind: str
    subject: str
    entry: Digest
    regressions: list[str]
    remedy: str | None


class Candidate(FactoryModel):
    schema_version: Literal["factory.factory-loop.candidate/v1"]
    base: HarnessVersion
    base_digest: Digest
    proposed: HarnessVersion
    proposed_digest: Digest
    change: dict[str, Any]
    derived_from: DerivedFrom
    proposer: Literal["rule", "submitted"]
    revision: Annotated[int, Field(ge=1, le=100)] = 1
    """A new revision of the same change is a new candidate (one evaluation each, all counted)."""
    reproduced_by: list[Name]
    task_set: Digest
    pins: dict[str, Digest]

    @property
    def candidate_id(self) -> str:
        return "fcand-" + self.content_digest()[7:19]


def change_key(cand: Candidate) -> str:
    """What makes two candidates the same change: failure, base and resulting loop configuration
    (not the revision, the proposer or the version's name and description)."""
    return digest_json(
        {"failure": cand.derived_from.failure, "base": cand.base_digest, "knobs": _knobs(cand.proposed)}
    )


def build(
    ts: TaskSet,
    failure_id: str,
    base_name: str,
    *,
    change: Mapping[str, Any] | None,
    pins: Mapping[str, str],
    revision: int = 1,
) -> Candidate:
    """The candidate for `failure_id` on `base_name`; `CandidateRefused` before anything runs."""
    rec = recorded(failure_id)
    try:
        base = ts.version(base_name)
    except ValueError:
        raise CandidateRefused([f"unknown_base:{_ident(base_name, 40)}"]) from None
    codes: list[str] = []
    reproduced = ts.reproducing(rec.id)
    if not reproduced:
        codes.append(f"no_reproduction:{rec.id}")
    if len(ts.split("regression")) < ts.scoring.promotion.min_regression_tasks:
        codes.append("insufficient_regression_tasks")
    remedy = remedy_for(rec)
    proposer: Literal["rule", "submitted"] = "submitted" if change is not None else "rule"
    if change is None:
        derived = remedy.apply(base) if remedy else None
        if remedy is None:
            codes.append(f"no_remedy:{rec.observed.source}:{rec.observed.code}")
        elif derived is None:
            codes.append("no_change")
        change = derived or {}
    if not codes:
        from mlops_factory.loops.factory.workspace import project_paths

        projects = [project_paths(t) for t in ts.tasks.values()]
        codes = refusals(base, change, remedy=remedy, projects=projects)
    if codes:
        raise CandidateRefused(codes)
    cls = rec.classification()
    label = remedy.code if (remedy and proposer == "rule") else "submitted"
    proposed = apply(
        base,
        change,
        name=f"{base.name}+{label}"[:64],
        description=f"{base.name} with a change for {rec.id} ({label})",
    )
    return Candidate(
        schema_version=CANDIDATE_SCHEMA,
        base=base,
        base_digest=base.digest,
        proposed=proposed,
        proposed_digest=proposed.digest,
        change=dict(change),
        derived_from=DerivedFrom(
            failure=rec.id,
            title=rec.title[:200],
            signal=f"{rec.observed.source}:{rec.observed.code}",
            kind=cls.kind,
            subject=cls.subject,
            entry=entry_digest(rec),
            regressions=list(rec.regressions),
            remedy=remedy.code if (remedy and proposer == "rule") else None,
        ),
        proposer=proposer,
        revision=revision,
        reproduced_by=reproduced,
        task_set=ts.digest,
        pins=dict(pins),
    )


__all__ = [
    "REMEDIES",
    "Candidate",
    "CandidateRefused",
    "build",
    "change_key",
    "entry_digest",
    "path_category",
    "recorded",
    "refusals",
    "remedy_for",
]
