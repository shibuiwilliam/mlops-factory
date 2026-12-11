"""Evidence records and the rules that decide whether evidence can mean `pass` (H01).

An evidence record can be `pass` only if every command exited 0, at least one
acceptance scenario exists, every scenario ran at least one test and all of
its tests passed. Skipped, missing or errored checks are never a pass.
The one exception to "exited 0" is a pytest command whose failed tests all
passed in the recorded serial re-run (`harness.rerun`, H20).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, model_validator

from mlops_factory.contracts.base import (
    Digest,
    FactoryModel,
    NonEmptyStr,
    NonNegFloat,
    NonNegInt,
    UtcDateTime,
)
from mlops_factory.harness.rerun import flaky_tests, passed_on_rerun

EVIDENCE_SCHEMA = "factory.evidence/v1"


class CommandResult(FactoryModel):
    name: NonEmptyStr
    argv: list[str]
    exit_code: int
    duration_seconds: NonNegFloat
    log_ref: str | None = None
    output_tail: str = ""
    # H20: the one serial re-run of failed tests; absent in older evidence
    retried_by: str | None = None  # on a failed command: the name of the command that ran its failures again
    failed_tests: list[str] = []  # on a failed command: the ids run again
    passed_tests: list[str] = []  # on the re-run: those of the ids that passed
    error_count: NonNegInt = 0  # pytest: setup, teardown and crash errors; never answered by a re-run


class ScenarioResult(FactoryModel):
    id: NonEmptyStr
    status: Literal["pass", "fail"]
    tests_matched: int
    tests_passed: int
    not_passed: list[str] = []
    unmatched_checks: list[str] = []


class Selection(FactoryModel):
    """Which tests one pytest verify command ran (ADR-0033): a feature task runs only its relevant
    tests, so targets outside the task are narrowed to its scenario checks or dropped."""

    command: NonEmptyStr
    requested: list[str]
    run: list[str]
    narrowed: list[str] = []  # requested targets replaced by the task's checks inside them
    dropped: list[str] = []  # requested targets with nothing relevant to the task


class EvidenceRecord(FactoryModel):
    schema_version: Literal["factory.evidence/v1"]
    task: NonEmptyStr
    kind: Literal["verify", "check"]
    task_spec_digest: Digest | None
    source_digest: Digest
    # source without the files verification tolerates (`tasks.strict_digest`, I07); absent in older evidence
    verified_digest: Digest | None = None
    # paths of tolerated files (records) that changed while the commands ran; never code
    bookkeeping_changed: list[str] = []
    code_digest: Digest | None = None  # source without bookkeeping files (ADR-0064); absent in older evidence
    git_head: str | None
    git_dirty: bool | None
    started_at: UtcDateTime
    ended_at: UtcDateTime
    commands: Annotated[list[CommandResult], Field(min_length=1)]
    scenarios: list[ScenarioResult]
    dependencies: dict[str, str] = {}
    protected_mismatch: list[str] = []
    resources: dict[str, float] = {}
    selection: list[Selection] = []
    flaky_rerun: list[str] = []  # tests that failed, then passed in the serial re-run (H20)
    status: Literal["pass", "fail"]
    reasons: list[str] = []

    @model_validator(mode="after")
    def _status_matches_contents(self) -> EvidenceRecord:
        recomputed, _ = judge(
            self.commands, self.scenarios, require_scenarios=True, protected_mismatch=self.protected_mismatch
        )
        if self.status == "pass" and recomputed != "pass":
            raise ValueError("evidence claims pass but its commands/scenarios do not")
        if self.flaky_rerun != flaky_tests(self.commands):
            raise ValueError("flaky_rerun does not list the tests the recorded re-runs passed")
        return self


def judge(
    commands: list[CommandResult],
    scenarios: list[ScenarioResult],
    *,
    require_scenarios: bool,
    protected_mismatch: list[str],
) -> tuple[str, list[str]]:
    reasons: list[str] = []
    for i, c in enumerate(commands):
        if c.exit_code != 0 and not passed_on_rerun(commands, i):
            reasons.append(f"command {c.name} exited {c.exit_code}")
    if require_scenarios and not scenarios:
        reasons.append("no acceptance scenarios: an empty report cannot pass")
    for s in scenarios:
        if s.tests_matched == 0:
            reasons.append(f"scenario {s.id}: no test ran (checks {s.unmatched_checks})")
        elif s.status != "pass":
            reasons.append(f"scenario {s.id}: {len(s.not_passed)} test(s) did not pass")
    for p in protected_mismatch:
        reasons.append(f"protected digest changed: {p}")
    return ("fail" if reasons else "pass"), reasons


def map_scenarios(checks_by_scenario: dict[str, list[str]], outcomes: dict[str, str]) -> list[ScenarioResult]:
    out = []
    for sid, checks in checks_by_scenario.items():
        matched: dict[str, str] = {}
        unmatched = []
        for chk in checks:
            hits = {
                n: o
                for n, o in outcomes.items()
                if n == chk
                or n.startswith(chk + "::")
                or n.startswith(chk + "[")
                or (chk.endswith("/") and n.startswith(chk))  # a directory (regression tasks)
            }
            if not hits:
                unmatched.append(chk)
            matched.update(hits)
        not_passed = sorted(n for n, o in matched.items() if o != "passed")
        ok = bool(matched) and not not_passed and not unmatched
        out.append(
            ScenarioResult(
                id=sid,
                status="pass" if ok else "fail",
                tests_matched=len(matched),
                tests_passed=len(matched) - len(not_passed),
                not_passed=not_passed[:50],
                unmatched_checks=unmatched,
            )
        )
    return out


def now_utc() -> datetime:
    return datetime.now(UTC)


def write_evidence(record: EvidenceRecord, evidence_dir: Path) -> Path:
    evidence_dir.mkdir(parents=True, exist_ok=True)
    stamp = record.ended_at.strftime("%Y%m%dT%H%M%S%fZ")
    path = evidence_dir / f"{record.kind}-{stamp}-{record.content_digest()[7:15]}.json"
    path.write_text(json.dumps(record.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n")
    return path


def latest_evidence(evidence_dir: Path, kind: str = "verify") -> tuple[Path, EvidenceRecord] | None:
    files = sorted(evidence_dir.glob(f"{kind}-*.json"))
    if not files:
        return None
    path = files[-1]
    return path, EvidenceRecord.model_validate_json(path.read_text())
