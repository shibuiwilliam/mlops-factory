"""Coverage table: requirement -> task -> status -> evidence digest vs the current source (Q04).

The point of this module is that the report can never overstate. A requirement row is `verified` only if
every task it names is `done` AND `tasks/evidence/<ID>.json` exists, validates (its status is recomputed
from its commands and scenarios, never taken from the file's own claim), belongs to that task, AND its
source digest equals the digest of the current source snapshot AND no human decision the row needs is
pending. Anything else is `partial`, `not_done` or `human_pending`, and the reason stays in the row.
`out_of_scope` marks what the report does not claim at all (a stated limit).

A `done` flag in a task file is therefore not evidence: it is checked against the evidence file, and the
evidence file is checked against the source as it is now (a later edit makes the row `partial` until the
task is verified again).
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import ValidationError

from mlops_factory.contracts.base import Role
from mlops_factory.contracts.tasks import TaskSpec
from mlops_factory.harness.evidence import EvidenceRecord, judge
from mlops_factory.harness.tasks import TaskError, load_task
from mlops_factory.layout import HUMAN_DECISIONS, TRACEABILITY_DOC
from mlops_factory.report.limits import limit
from mlops_factory.snapshot import take_snapshot

Status = Literal["verified", "partial", "not_done", "human_pending", "out_of_scope"]
STATUSES: tuple[Status, ...] = ("verified", "partial", "not_done", "human_pending", "out_of_scope")
TRACEABILITY = TRACEABILITY_DOC
HUMAN_SCHEMA = "factory.report.human-decisions/v1"

# requirements whose evidence is incomplete until a person has acted (the automated checks drive the
# mechanism with simulated operators; ADR-0059, the section on how human operations are handled)
HUMAN_REQUIRED: dict[str, str] = {
    "Human-in-the-loop": (
        "a person must perform and record the review and approval (runbooks/human-review.md)"
    ),
}
# rows added for what the report explicitly does not claim: (requirement, limit id)
OUT_OF_SCOPE_ROWS: tuple[tuple[str, str], ...] = (
    ("法令・規制への準拠", "no_guarantee_legal"),
    ("本番の金融不正への有効性", "no_guarantee_fraud"),
    ("実利用者のCTR向上", "no_guarantee_ctr"),
    ("因果効果", "no_guarantee_causal"),
    ("高可用性（HA）", "single_mac_no_ha"),
)

MILESTONES = (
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
)

_ITEM = re.compile(r"^([A-Z])(\d{2})(?:[–\-]([A-Z])?(\d{2}))?$")


class CoverageError(ValueError):
    pass


@dataclass(frozen=True)
class TaskCheck:
    task: str
    status: Status
    reason: str  # why it is not verified; empty only when verified
    task_status: str | None = None
    evidence_ref: str | None = None
    evidence_source_digest: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if v not in (None, "")}


@dataclass(frozen=True)
class CoverageRow:
    requirement: str
    implementation: str  # the traceability cell, as written
    evidence_text: str  # what the plan says would prove it
    status: Status
    reasons: tuple[str, ...]
    tasks: tuple[TaskCheck, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "requirement": self.requirement,
            "implementation": self.implementation,
            "status": self.status,
            "reasons": list(self.reasons),
            "tasks": [t.as_dict() for t in self.tasks],
        }


@dataclass(frozen=True)
class CoverageReport:
    rows: tuple[CoverageRow, ...]
    source_digest: str

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = dict.fromkeys(STATUSES, 0)
        for r in self.rows:
            out[r.status] += 1
        return out

    def inconsistencies(self) -> list[str]:
        """Rows that claim more than their task checks support (a forged or hand-edited report)."""
        bad: list[str] = []
        for r in self.rows:
            if r.status == "verified":
                if not r.tasks:
                    bad.append(f"{r.requirement}: verified with no task")
                bad += [
                    f"{r.requirement}: verified but {t.task} is {t.status}"
                    for t in r.tasks
                    if t.status != "verified"
                ]
            if r.status != "verified" and r.status != "out_of_scope" and not r.reasons:
                bad.append(f"{r.requirement}: {r.status} without a reason")
        return bad

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "factory.report.coverage/v1",
            "source_digest": self.source_digest,
            "counts": self.counts(),
            "rows": [r.as_dict() for r in self.rows],
        }

    def markdown(self) -> str:
        c = self.counts()
        lines = [
            f"現在のsource snapshot：`{self.source_digest}`",
            "",
            "集計：" + "、".join(f"{k} {c[k]}" for k in STATUSES),
            "",
            "| 要求 | 状態 | 主実装 | 理由（verifiedでない行） |",
            "|---|---|---|---|",
        ]
        for r in self.rows:
            why = "<br>".join(_cell(x) for x in r.reasons) if r.reasons else ""
            lines.append(f"| {_cell(r.requirement)} | **{r.status}** | {_cell(r.implementation)} | {why} |")
        return "\n".join(lines) + "\n"


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


# ----------------------------------------------------------------------------- traceability parsing


def expand(cell: str) -> tuple[list[str], list[str]]:
    """Task ids named by a traceability cell and the items it cannot read.

    A cell lists ranges such as `H01–H05` and ids such as `C01`, separated by commas (ideographic U+3001,
    ASCII or full-width U+FF0C)."""
    ids: list[str] = []
    unreadable: list[str] = []
    for raw in re.split(r"[、,，]", cell):
        item = raw.strip()
        if not item:
            continue
        m = _ITEM.match(item)
        if not m:
            unreadable.append(item)
            continue
        letter, lo, letter2, hi = m.groups()
        if hi is None:
            ids.append(f"{letter}{lo}")
        elif letter2 not in (None, letter) or int(hi) < int(lo):
            unreadable.append(item)
        else:
            ids += [f"{letter}{n:02d}" for n in range(int(lo), int(hi) + 1)]
    return list(dict.fromkeys(ids)), unreadable


def parse_traceability(text: str) -> list[tuple[str, str, str]]:
    """(requirement, implementation cell, evidence cell) of the first table of the traceability document."""
    rows: list[tuple[str, str, str]] = []
    seen_header = False
    for line in text.splitlines():
        if not line.startswith("|"):
            if rows:
                break  # the table ended
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if not seen_header:
            seen_header = cells[:2] == ["要求", "主実装"]
            continue
        if set("".join(cells)) <= set("-: "):
            continue
        if len(cells) >= 3:
            rows.append((cells[0], cells[1], cells[2]))
    if not rows:
        raise CoverageError(
            "no requirement table (| 要求 | 主実装 | 受入証拠 |) in the traceability document"
        )
    return rows


# ----------------------------------------------------------------------------- human decisions


@dataclass(frozen=True)
class HumanDecisions:
    """Recorded human confirmations by requirement name or task id. Only a human role counts."""

    confirmed: frozenset[str] = frozenset()
    pending: Mapping[str, str] = field(default_factory=dict)  # key -> reason
    ignored: Mapping[str, str] = field(default_factory=dict)  # key -> why a record did not count

    @staticmethod
    def load(path: Path) -> HumanDecisions:
        if not path.is_file():
            return HumanDecisions()
        try:
            doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except (OSError, yaml.YAMLError) as exc:
            raise CoverageError(f"{path}: cannot read human decisions: {exc}") from exc
        if not isinstance(doc, dict) or doc.get("schema_version") != HUMAN_SCHEMA:
            raise CoverageError(f"{path}: schema_version must be {HUMAN_SCHEMA}")
        confirmed: set[str] = set()
        pending: dict[str, str] = {}
        ignored: dict[str, str] = {}
        for d in doc.get("decisions") or []:
            key = str(d.get("requirement") or d.get("task") or "")
            if not key:
                raise CoverageError(f"{path}: a decision names neither a requirement nor a task")
            if d.get("status") == "pending":
                pending[key] = str(d.get("note") or "pending")
                continue
            by = d.get("decided_by") or {}
            role = str(by.get("role", ""))
            if (
                d.get("status") != "confirmed"
                or role not in {r.value for r in Role}
                or not by.get("actor_id")
            ):
                ignored[key] = "record is not a confirmation by a named role"
            elif role in (Role.agent.value, Role.service.value):
                ignored[key] = f"a {role} cannot confirm a human decision (self-approval is refused)"
            else:
                confirmed.add(key)
        return HumanDecisions(frozenset(confirmed), pending, ignored)


# ----------------------------------------------------------------------------- task checks


def evidence_path(root: Path, task_id: str) -> Path:
    return root / "tasks" / "evidence" / f"{task_id}.json"


def _read_evidence(root: Path, spec: TaskSpec) -> tuple[EvidenceRecord | None, TaskCheck | None]:
    """The task's evidence if it is valid, about this task and passing; else the partial check saying why."""
    tid = spec.id
    path = evidence_path(root, tid)
    ref = f"tasks/evidence/{tid}.json"

    def partial(why: str, digest: str | None = None) -> tuple[None, TaskCheck]:
        return None, TaskCheck(tid, "partial", why, spec.status, ref if path.is_file() else None, digest)

    if not path.is_file():
        return partial(f"{tid} is marked done but {ref} does not exist")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("not an object")
        data.pop("local_evidence_ref", None)  # the committed summary's extra key
        data.pop("bookkeeping_changed_after_verify", None)  # I07: records written after the evidence
        ev = EvidenceRecord.model_validate(data)
    except (OSError, ValueError, ValidationError) as exc:
        return partial(f"{ref} is not a valid evidence record: {str(exc).splitlines()[0][:160]}")
    if ev.task != tid:
        return partial(f"{ref} is the evidence of {ev.task}", ev.source_digest)
    status, why = judge(
        ev.commands, ev.scenarios, require_scenarios=True, protected_mismatch=ev.protected_mismatch
    )
    if status != "pass" or ev.status != "pass":
        detail = "; ".join(why or ev.reasons)[:160]
        return partial(f"{ref} does not show a pass ({detail})", ev.source_digest)
    return ev, None


@dataclass(frozen=True)
class RegressionCover:
    """A passing regression task whose evidence was taken on the current code, and what it covers."""

    task: str
    milestone: str
    closure: frozenset[str]  # the task and everything it depends on, transitively

    def covers(self, spec: TaskSpec) -> bool:
        earlier = spec.milestone in MILESTONES and MILESTONES.index(spec.milestone) < MILESTONES.index(
            self.milestone
        )
        return spec.id in self.closure or earlier


def regression_covers(root: Path, current_code_digest: str | None) -> list[RegressionCover]:
    """Regression tasks (kind `regression`, done) with valid passing evidence that carries a `code_digest`
    equal to the current one. A regression without a code digest, or on other code, covers nothing."""
    if current_code_digest is None:
        return []
    specs: dict[str, TaskSpec] = {}
    for p in sorted((root / "tasks").glob("*.yaml")):
        try:
            specs[p.stem] = load_task(root, p.stem)
        except TaskError:
            continue
    out = []
    for spec in specs.values():
        if spec.kind != "regression" or spec.status != "done":
            continue
        ev, _ = _read_evidence(root, spec)
        if ev is None or ev.code_digest is None or ev.code_digest != current_code_digest:
            continue
        closure: set[str] = set()
        todo = [spec.id]
        while todo:
            t = todo.pop()
            if t in closure:
                continue
            closure.add(t)
            todo += list(specs[t].depends_on) if t in specs else []
        out.append(RegressionCover(spec.id, spec.milestone, frozenset(closure)))
    return out


def check_evidence(
    root: Path,
    spec: TaskSpec,
    current_digest: str,
    current_code_digest: str | None = None,
    covers: Sequence[RegressionCover] = (),
) -> TaskCheck:
    """`verified` only for a done task whose evidence is valid, passing, about this task and current.

    Current means: the evidence's `source_digest` equals the digest of the whole current snapshot, or its
    `code_digest` (the snapshot without `BOOKKEEPING`) equals the current one. Otherwise the task is
    `verified` only through a regression task (`covers`): its own evidence is valid and passing but not
    current, while the latest evidence of a regression task that covers the task's milestone is passing on
    the current code. Everything else stays `partial` with the reason (ADR-0064)."""
    tid = spec.id
    ref = f"tasks/evidence/{tid}.json"
    ev, failure = _read_evidence(root, spec)
    if failure is not None or ev is None:
        assert failure is not None
        return failure
    if ev.source_digest == current_digest or (
        ev.code_digest is not None and ev.code_digest == current_code_digest
    ):
        return TaskCheck(tid, "verified", "", spec.status, ref, ev.source_digest)
    cover = next((c for c in covers if c.covers(spec)), None)
    if cover is not None:
        return TaskCheck(
            tid,
            "verified",
            f"verified by regression {cover.task} (the evidence of {tid} is not on the current code; "
            f"{cover.task} passed on it)",
            spec.status,
            ref,
            ev.source_digest,
        )
    what = (
        "its code digest differs from the current code"
        if ev.code_digest is not None and current_code_digest is not None
        else f"it verified source {ev.source_digest[:19]}, the current source is {current_digest[:19]}"
    )
    return TaskCheck(
        tid,
        "partial",
        f"the evidence of {tid} is stale: {what}, and no passing regression task on the current code "
        "covers it; verify it again",
        spec.status,
        ref,
        ev.source_digest,
    )


def check_task(
    root: Path,
    task_id: str,
    current_digest: str,
    human: HumanDecisions,
    current_code_digest: str | None = None,
    covers: Sequence[RegressionCover] = (),
) -> TaskCheck:
    try:
        spec = load_task(root, task_id)
    except TaskError as exc:
        return TaskCheck(task_id, "not_done", f"{task_id} is not defined or invalid: {str(exc)[:160]}")
    st = spec.status
    if st == "done":
        check = check_evidence(root, spec, current_digest, current_code_digest, covers)
    elif st == "waiting_human":
        check = TaskCheck(task_id, "human_pending", f"{task_id} waits for a human decision", st)
    elif st == "in_progress":
        check = TaskCheck(task_id, "partial", f"{task_id} is in progress", st)
    else:
        check = TaskCheck(task_id, "not_done", f"{task_id} is {st}", st)
    if task_id in human.pending and check.status == "verified":
        check = TaskCheck(
            task_id, "human_pending", f"{task_id}: {human.pending[task_id]}", st, check.evidence_ref
        )
    return check


def _row_status(checks: list[TaskCheck]) -> Status:
    states = {c.status for c in checks}
    if states == {"verified"}:
        return "verified"
    if states == {"not_done"}:
        return "not_done"
    if states <= {"verified", "human_pending"}:
        return "human_pending"
    return "partial"


def build_coverage(
    root: Path,
    *,
    current_digest: str | None = None,
    current_code_digest: str | None = None,
    human: HumanDecisions | None = None,
    traceability: str | None = None,
) -> CoverageReport:
    """The coverage table of `root` against its current source snapshot."""
    if current_digest is None:
        snap = take_snapshot(root)
        current_digest = snap.digest
        current_code_digest = current_code_digest or snap.code_digest
    digest = current_digest
    decisions = human if human is not None else HumanDecisions.load(root / HUMAN_DECISIONS)
    text = traceability if traceability is not None else (root / TRACEABILITY).read_text(encoding="utf-8")
    covers = regression_covers(root, current_code_digest)
    cache: dict[str, TaskCheck] = {}
    rows: list[CoverageRow] = []
    for requirement, impl, proof in parse_traceability(text):
        ids, unreadable = expand(impl)
        checks = []
        for tid in ids:
            if tid not in cache:
                cache[tid] = check_task(root, tid, digest, decisions, current_code_digest, covers)
            checks.append(cache[tid])
        reasons = [c.reason for c in checks if c.reason]  # also why a verified task is verified
        reasons += [f"cannot read task reference {u!r}" for u in unreadable]
        if not checks:
            reasons.append("no task is named for this requirement")
        status: Status = _row_status(checks) if checks else "not_done"
        if unreadable and status == "verified":
            status = "partial"
        if requirement in HUMAN_REQUIRED and requirement not in decisions.confirmed:
            reasons.append(
                f"human decision pending: {HUMAN_REQUIRED[requirement]}"
                + (f" ({decisions.ignored[requirement]})" if requirement in decisions.ignored else "")
            )
            if status == "verified":
                status = "human_pending"
        if requirement in decisions.pending and status == "verified":
            reasons.append(f"human decision pending: {decisions.pending[requirement]}")
            status = "human_pending"
        rows.append(CoverageRow(requirement, impl, proof, status, tuple(reasons), tuple(checks)))
    for requirement, limit_id in OUT_OF_SCOPE_ROWS:
        rows.append(
            CoverageRow(
                requirement, "—", "—", "out_of_scope", (f"限界として明記：{limit(limit_id).text}",), ()
            )
        )
    return CoverageReport(tuple(rows), digest)
