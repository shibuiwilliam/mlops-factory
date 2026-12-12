"""Test helpers for G03: a temporary anomaly project whose candidates went through the G02 intake.

`build_template(dest)` builds the project once (synthetic fixture readings, structure checks only,
never performance evidence):

1. the U01 anomaly project (`testing.anomaly`), the operation policy, staged inputs, trained models;
2. an evaluation contract version sized for the fixture holdout (`FIXTURE_CONTRACT`), as the
   evaluation_owner would decide it *in this temporary copy*;
3. `blocked`: an iforest candidate frozen under the anomaly business contract as it is in the
   repository (the loss assumption is `unknown` and blocks `approve_release`), with a passing
   report from the G02 intake (`run_acceptance`);
4. the business owner's decision on the loss assumption (again only in the temporary copy), then
   `DECIDED` iforest candidates (different source snapshots) with passing intake reports, and
   `SPARES` candidates that were frozen but never evaluated.

`shared_template(tmp_path_factory)` builds it once per test session (pytest-xdist workers share it
under a file lock); `world(template, dest)` copies it for one test and registers one token per actor
(model operator, business owner, factory admin, agent, service). Tokens exist only in memory.
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from functools import cached_property
from pathlib import Path
from typing import Any

import yaml
from filelock import FileLock

from mlops_factory.approval.permits import PermitDesk, PermitRecord, PermitRequest
from mlops_factory.approval.review import tracked_model_cards
from mlops_factory.approval.tokens import load_token_hashes, register_actor
from mlops_factory.contracts.base import Role
from mlops_factory.contracts.manifests import EvaluationReport, ReleaseTarget
from mlops_factory.contracts.registry import load_document
from mlops_factory.interfaces.evaluation import load_report, report_path, save_report
from mlops_factory.lineage.freeze import bundle_object_digest, load_candidate
from mlops_factory.objects import object_dir
from mlops_factory.paths import FactoryPaths

T0 = datetime(2026, 11, 16, 9, 0, tzinfo=UTC)
CASE = "anomaly_demo"
DECIDED = 3
SPARES = 2
FIXTURE_CONTRACT = {"version": 3, "absolute_floor": 0.001, "min_samples": {"positives": 5, "negatives": 5}}
ACTORS: dict[str, Role] = {
    "operator": Role.model_operator,
    "owner": Role.business_owner,
    "admin": Role.factory_admin,
    "claude": Role.agent,
    "svc": Role.service,
}
TARGET = ReleaseTarget(case=CASE)
TEMPLATE_FILE = "g03-template.json"


class Clock:
    def __init__(self, t: datetime) -> None:
        self.t = t

    def __call__(self) -> datetime:
        return self.t

    def advance(self, **kw: float) -> datetime:
        self.t += timedelta(**kw)
        return self.t


@dataclass
class Releases:
    """The release that serves each case now (S05 owns the real one)."""

    current: dict[str, str | None] = field(default_factory=dict)

    def __call__(self, case: str) -> str | None:
        return self.current.get(case)


def contract_file(root: Path, kind: str) -> Path:
    return root / "contracts" / "cases" / CASE / f"{kind}.yaml"


def _update_yaml(p: Path, fn: Any) -> None:
    doc = yaml.safe_load(p.read_text(encoding="utf-8"))
    fn(doc)
    p.write_text(yaml.safe_dump(doc, allow_unicode=True, sort_keys=False), encoding="utf-8")


def decide_loss_assumption(root: Path, value: float = 10.0) -> None:
    """In a temporary copy only: the business owner decides `missed_failure_cost`."""

    def set_value(doc: dict[str, Any]) -> None:
        doc["loss_assumptions"][0]["value"] = value

    _update_yaml(contract_file(root, "business"), set_value)


def write_evaluation_contract(root: Path, **changes: Any) -> str:
    """A new evaluation contract version in a temporary copy (as the evaluation_owner would)."""
    _update_yaml(contract_file(root, "evaluation"), lambda doc: doc.update(changes))
    return load_document(contract_file(root, "evaluation")).content_digest()


@dataclass(frozen=True)
class Template:
    root: Path
    blocked: str
    blocked_report: str
    candidates: tuple[str, ...]
    reports: tuple[str, ...]
    requests: tuple[str, ...]
    spares: tuple[str, ...]

    @property
    def undecided_business(self) -> Path:
        return self.root.parent / "business.undecided.yaml"


def build_template(dest: Path) -> Template:
    from mlops_factory.cases.anomaly_demo.candidate import freeze_candidate
    from mlops_factory.evaluation.acceptance import evidence_problems, run_acceptance
    from mlops_factory.lineage.toy import REPO
    from mlops_factory.testing import anomaly_demo as anomaly_project

    root = anomaly_project.make_project(dest)
    policy = root / "contracts" / "policy" / "operations.yaml"
    policy.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(REPO / "contracts" / "policy" / "operations.yaml", policy)
    anomaly_project.stage_inputs(root)
    store = anomaly_project.local_store(root)
    anomaly_project.train(root, store)
    write_evaluation_contract(root, **FIXTURE_CONTRACT)
    paths = FactoryPaths(root)

    def freeze_iforest() -> str:
        fc = freeze_candidate(
            root, "iforest", store, request_id="req-g03-freeze", budget_reservation_id="res-g03-freeze"
        )
        return fc.digest

    def accepted(candidate: str, request_id: str) -> str:
        res = run_acceptance(paths, candidate, request_id=request_id)
        problems = evidence_problems(paths, res.report_digest)
        if res.report.verdict != "pass" or problems:
            raise RuntimeError(f"template evaluation is not current passing evidence: {problems}")
        return res.report_digest

    blocked = freeze_iforest()
    blocked_report = accepted(blocked, "req-g03-blocked")
    shutil.copyfile(contract_file(root, "business"), dest / "business.undecided.yaml")
    decide_loss_assumption(root)
    candidates, reports, requests = [], [], []
    (root / "docs").mkdir(exist_ok=True)
    for k in range(DECIDED):
        (root / "docs" / "variant.txt").write_text(f"another source snapshot {k}\n")
        c = freeze_iforest()
        requests.append(f"req-g03-{k}")
        candidates.append(c)
        reports.append(accepted(c, requests[-1]))
    spares = []
    for k in range(SPARES):
        (root / "docs" / "variant.txt").write_text(f"a spare candidate's source snapshot {k}\n")
        spares.append(freeze_iforest())
    t = Template(
        root, blocked, blocked_report, tuple(candidates), tuple(reports), tuple(requests), tuple(spares)
    )
    body = {
        "root": str(root),
        "blocked": blocked,
        "blocked_report": blocked_report,
        "candidates": candidates,
        "reports": reports,
        "requests": requests,
        "spares": spares,
    }
    tmp = dest / f".{TEMPLATE_FILE}.tmp"
    tmp.write_text(json.dumps(body), encoding="utf-8")
    os.replace(tmp, dest / TEMPLATE_FILE)
    return t


def shared_template(tmp_path_factory: Any) -> Template:
    """One template per test session; pytest-xdist workers share the session's base directory."""
    base = tmp_path_factory.getbasetemp()
    shared = base.parent if os.environ.get("PYTEST_XDIST_WORKER") else base
    dest = shared / "g03-approval-template"
    with FileLock(str(dest) + ".lock"):
        marker = dest / TEMPLATE_FILE
        if not marker.is_file():
            if dest.exists():
                shutil.rmtree(dest)  # an interrupted build
            dest.mkdir(parents=True)
            return build_template(dest)
    d = json.loads(marker.read_text(encoding="utf-8"))
    return Template(
        Path(d["root"]),
        d["blocked"],
        d["blocked_report"],
        tuple(d["candidates"]),
        tuple(d["reports"]),
        tuple(d["requests"]),
        tuple(d["spares"]),
    )


@dataclass
class ApprovalWorld:
    root: Path
    template: Template
    tokens: dict[str, str]  # actor -> plain token (exists only inside the test)
    clock: Clock = field(default_factory=lambda: Clock(T0))
    releases: Releases = field(default_factory=Releases)

    @property
    def paths(self) -> FactoryPaths:
        return FactoryPaths(self.root)

    @property
    def candidates(self) -> list[str]:
        return list(self.template.candidates)

    @property
    def reports(self) -> list[str]:
        return list(self.template.reports)

    @property
    def requests(self) -> list[str]:
        return list(self.template.requests)

    @cached_property
    def tracking(self) -> Any:
        from mlops_factory.testing import anomaly_demo as anomaly_project

        return anomaly_project.local_store(self.root)

    def hashes(self) -> dict[str, tuple[str, Role]]:
        return load_token_hashes(self.paths)

    def desk(self) -> PermitDesk:
        return PermitDesk(
            self.paths,
            tokens=self.hashes(),
            current_release=self.releases,
            model_card=tracked_model_cards(self.paths, self.tracking),
            clock=self.clock,
        )

    def report_of(self, candidate: str) -> str:
        """The passing intake report of a template candidate."""
        t = self.template
        if candidate == t.blocked:
            return t.blocked_report
        return t.reports[t.candidates.index(candidate)]

    def forged_report(self, candidate: str, **over: Any) -> EvaluationReport:
        """A plausible passing report written outside the intake (real evaluator, data, contract)."""
        real = load_report(self.paths, self.report_of(candidate))
        data = real.model_dump(mode="python") | {"reasons": ["written directly, not by the intake"]}
        data.update(over)
        return EvaluationReport.model_validate(data)

    def save_forged(self, candidate: str, **over: Any) -> str:
        return save_report(self.paths, self.forged_report(candidate, **over))

    def report_file(self, digest: str) -> Path:
        return report_path(self.paths, digest)

    def bundle_file(self, candidate: str) -> Path:
        man = load_candidate(self.paths, candidate)
        model = next(a for a in man.artifacts if a.path.startswith("model/"))
        return object_dir(self.paths.objects, bundle_object_digest(man)) / "artifacts" / model.path

    def request(
        self,
        candidate: str,
        report: str,
        review: str,
        *,
        key: str = "issue-0001",
        expected: str | None = None,
        **over: Any,
    ) -> PermitRequest:
        return PermitRequest(
            idempotency_key=key,
            candidate=candidate,
            evaluation_report=report,
            target=over.pop("target", TARGET),
            expected_current_release=expected,
            review=review,
            **over,
        )

    def approve(self, desk: PermitDesk, candidate: str, *, key: str, **over: Any) -> PermitRecord:
        """Review (presented) and issue as the model operator, with the candidate's intake report."""
        report = self.report_of(candidate)
        packet = desk.review(evaluation_report=report)
        expected = self.releases(CASE)
        req = self.request(candidate, report, packet.digest, key=key, expected=expected, **over)
        return desk.issue(self.tokens["operator"], req).record


def world(template: Template, dest: Path) -> ApprovalWorld:
    from mlops_factory.control.ledger import Ledger

    root = dest / "proj"
    shutil.copytree(template.root, root, symlinks=True)
    shutil.copyfile(template.undecided_business, dest / "business.undecided.yaml")
    with Ledger(FactoryPaths(root).control_db):
        pass  # migrate once before any concurrent writer
    paths = FactoryPaths(root)
    tokens = {actor: register_actor(paths, actor, role) for actor, role in ACTORS.items()}
    copy = Template(
        root,
        template.blocked,
        template.blocked_report,
        template.candidates,
        template.reports,
        template.requests,
        template.spares,
    )
    return ApprovalWorld(root=root, template=copy, tokens=tokens)
