"""G02-S10: `factory acceptance` through the real CLI (added by the orchestrator at integration).

The temporary anomaly project is built from synthetic fixture readings: under the decided v2
contract its holdout is too small, so the verdict is `inconclusive`; the check is structural
(stored report, idempotent resend, refusal codes, nothing row-level printed).

G05-S1: the command is a person's operation. A caller that cannot authenticate a human actor of a role the
approval policy allows to `evaluate` is refused before anything is admitted, and the authenticated actor is
the one the ledger records.
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pandas as pd

from mlops_factory.approval.audit import AuditTrail
from mlops_factory.approval.tokens import register_actor
from mlops_factory.cases.anomaly_demo.candidate import freeze_candidate
from mlops_factory.contracts.base import Role
from mlops_factory.control.db import connect
from mlops_factory.control.ledger import Ledger
from mlops_factory.interfaces.evaluation import load_report
from mlops_factory.loops.refusals import ENV_REFUSALS
from mlops_factory.paths import FactoryPaths
from mlops_factory.testing import anomaly_demo as anomaly_project

REPO = Path(__file__).resolve().parents[2]
TOKEN_ENV = "FACTORY_OPERATOR_TOKEN"


def _cli(
    root: Path, *args: str, token: str | None = None, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    """The real command as a person's shell runs it: no agent session marker, no terminal."""
    markers = {var for var, _ in ENV_REFUSALS}
    base = {k: v for k, v in os.environ.items() if k not in markers and k != TOKEN_ENV}
    if token is not None:
        base[TOKEN_ENV] = token
    return subprocess.run(
        [sys.executable, "-m", "mlops_factory.cli.main", *args],
        cwd=root,
        env={**base, "FACTORY_PROJECT_ROOT": str(root), **(env or {})},
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=600,
    )


def _evaluation_events(paths: FactoryPaths) -> list[tuple[str, str]]:
    with Ledger(paths.control_db) as led:
        return [(e["kind"], e["actor"]) for e in led.events() if e["entity"] in ("evaluation", "request")]


def test_acceptance_cli_prints_the_development_view_only(tmp_path: Path) -> None:
    root = anomaly_project.make_project(tmp_path)
    anomaly_project.stage_inputs(root)
    store = anomaly_project.local_store(root)
    anomaly_project.train(root, store)
    fc = freeze_candidate(root, "baseline", store, request_id="req-cli", budget_reservation_id="res-cli")
    paths = FactoryPaths(root)
    (root / "contracts" / "policy").mkdir(parents=True, exist_ok=True)
    shutil.copy(REPO / "contracts/policy/operations.yaml", root / "contracts/policy/operations.yaml")
    tokens = {
        "alice": register_actor(paths, "alice", Role.model_operator),
        "bob": register_actor(paths, "bob", Role.business_owner),
        "claude": register_actor(paths, "claude", Role.agent),
    }
    alice = tokens["alice"]
    args = ("acceptance", "--case", "anomaly_demo", "--candidate", fc.digest, "--request-id", "req-cli")
    before = _evaluation_events(paths)

    # --- who cannot run it: each is refused with a reason, before anything is admitted
    bare = _cli(root, *args)
    assert bare.returncode == 64 and TOKEN_ENV in bare.stderr and bare.stdout == "", bare.stdout + bare.stderr
    refusals: list[tuple[str, tuple[str, ...], str, dict[str, str] | None]] = [
        ("unauthenticated", (), "fct_" + "0" * 43, None),
        ("self_approval", (), tokens["claude"], None),
        ("role_not_allowed", (), tokens["bob"], None),  # `evaluate` is not a business owner's operation
        ("actor_mismatch", ("--actor", "mallory"), alice, None),
        ("actor_mismatch", ("--actor", "agent"), alice, None),  # the old default label
        *(("inside_agent_session", (), alice, {var: value}) for var, value in ENV_REFUSALS),
    ]
    for code, extra, token, env in refusals:
        out = _cli(root, *args, *extra, token=token, env=env)
        assert out.returncode == 1 and out.stdout == "", (code, out.stdout, out.stderr[-2000:])
        error = json.loads(out.stderr.strip().splitlines()[-1])
        assert error["error"] == code and error["reasons"], (code, error)
        assert not any(t in out.stderr for t in (*tokens.values(), token)), code
    assert _evaluation_events(paths) == before  # nothing was admitted or evaluated

    # --- the authenticated person
    out = _cli(root, *args, token=alice)
    assert out.returncode == 0, out.stderr[-3000:]
    view = json.loads(out.stdout)
    assert view["state"] == "completed" and view["candidate"] == fc.digest
    assert view["verdict"] in {"pass", "fail", "inconclusive"} and view["isolation"] == "native_logical"
    report = load_report(paths, view["report"])  # stored, digest re-checked
    assert report.candidate == fc.digest and report.verdict == view["verdict"]

    # nothing row-level reaches the development loop: no row ids, no per-row fields
    acc_ids = pd.read_parquet(
        paths.operator / "acceptance" / "anomaly_demo" / "acceptance.parquet", columns=["row_id"]
    )
    printed = out.stdout + out.stderr
    assert not any(str(r) in printed for r in acc_ids["row_id"].astype(str) if len(str(r)) >= 6)
    assert "row_id" not in printed and "Machine failure" not in printed

    # the ledger records the authenticated actor for the evaluation, never a self-declared label
    new = _evaluation_events(paths)[len(before) :]
    assert new and {actor for _, actor in new} == {"alice"}, new

    # a resend returns the same stored report (one logical evaluation); a matching label is accepted
    again = _cli(root, *args, "--actor", "alice", token=alice)
    assert again.returncode == 0 and json.loads(again.stdout)["report"] == view["report"]

    # an unknown candidate is refused with a reason code; the wrong case is a usage error
    unknown = "sha256:" + "0" * 64
    bad = _cli(root, "acceptance", "--candidate", unknown, "--request-id", "req-cli", token=alice)
    assert bad.returncode == 1 and json.loads(bad.stdout)["state"] == "refused"
    wrong = _cli(
        root,
        "acceptance",
        "--case",
        "fraud_demo",
        "--candidate",
        fc.digest,
        "--request-id",
        "req-cli",
        token=alice,
    )
    assert wrong.returncode == 64
    assert {actor for _, actor in _evaluation_events(paths)[len(before) :]} == {"alice"}

    # the approval audit holds every decision with the reason or the actor, and no token
    conn = connect(paths.control_db)
    try:
        trail = AuditTrail(conn)
        assert trail.verify() == []
        entries = trail.entries()
    finally:
        conn.close()
    assert [e.detail["reason_code"] for e in entries if e.outcome == "deny"] == [
        "token_unavailable",
        *(code for code, *_ in refusals),
    ]
    allowed = [e for e in entries if e.outcome == "allow"]
    assert allowed and {(e.actor_id, e.detail["operation"]) for e in allowed} == {("alice", "acceptance")}
    ledger = sqlite3.connect(f"file:{paths.control_db}?mode=ro", uri=True)
    try:
        recorded = "\n".join(ledger.iterdump())
    finally:
        ledger.close()
    assert not any(t in recorded for t in tokens.values())
