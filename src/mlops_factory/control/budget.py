"""Budget reservation, settlement and the kill switch (W03).

- A reservation names one or more scopes (e.g. `request:req-1`, `profile:lite`,
  `session:claude`) and amounts per dimension. It is admitted atomically
  (one IMMEDIATE transaction) only if every scope has a known limit for every
  requested dimension and `used + reserved + amount <= limit` in each.
- An idempotency key returns the same reservation; settlement is idempotent,
  so a lost response never double-charges. A failed spawn releases its hold.
- Unknown cost poisons paid dimensions: once a settled charge reports an
  unknown paid amount (e.g. the CLI gave no cost), new paid reservations in that
  scope are refused until an operator records the real amount. Non-paid
  dimensions (wall/CPU time) are unaffected.
- The kill switch is a control flag; while set, new reservations are refused and
  executors stop the jobs they own.
CPU time, wall time, estimated LLM cost and billed cost stay separate.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from mlops_factory.control.db import write_tx
from mlops_factory.control.ledger import IdempotencyConflict, Ledger, LedgerError

STOP_FLAG = "stop"


class BudgetDenied(LedgerError):
    pass


@dataclass(frozen=True)
class Reservation:
    reservation_id: str
    state: str
    scopes: tuple[str, ...]
    amounts: dict[str, float]


def load_budget_policy(root: Path) -> dict[str, Any]:
    data: dict[str, Any] = yaml.safe_load((root / "contracts/policy/budgets.yaml").read_text())
    return data


class Budget:
    def __init__(self, ledger: Ledger, paid_dimensions: Iterable[str] = ("llm_usd_estimated",)) -> None:
        self.ledger = ledger
        self.conn = ledger.conn
        self.paid = frozenset(paid_dimensions)

    # ------------------------------------------------------------------ limits & flags

    def set_limits(self, scope: str, limits: Mapping[str, float], *, source: str) -> None:
        if any(v < 0 for v in limits.values()):
            raise ValueError("budget limits must be non-negative")
        now = self.ledger.now()
        with write_tx(self.conn):
            self.conn.execute(
                "INSERT INTO budgets(scope, limits_json, source, created_at, updated_at) VALUES (?,?,?,?,?)"
                " ON CONFLICT(scope) DO UPDATE SET limits_json=excluded.limits_json, source=excluded.source,"
                " updated_at=excluded.updated_at",
                (scope, json.dumps(dict(limits), sort_keys=True), source, now, now),
            )
            self.ledger._append_event("budget", scope, "limits_set", source, detail={"limits": dict(limits)})

    def limits(self, scope: str) -> dict[str, float] | None:
        r = self.conn.execute("SELECT limits_json FROM budgets WHERE scope=?", (scope,)).fetchone()
        return None if r is None else {k: float(v) for k, v in json.loads(r["limits_json"]).items()}

    def set_flag(self, name: str, value: str, *, actor: str, reason: str) -> None:
        with write_tx(self.conn):
            self.conn.execute(
                "INSERT INTO flags(name, value, set_by, reason, updated_at) VALUES (?,?,?,?,?)"
                " ON CONFLICT(name) DO UPDATE SET value=excluded.value, set_by=excluded.set_by,"
                " reason=excluded.reason, updated_at=excluded.updated_at",
                (name, value, actor, reason, self.ledger.now()),
            )
            self.ledger._append_event("flag", name, "set", actor, detail={"value": value, "reason": reason})

    def flag(self, name: str) -> str | None:
        r = self.conn.execute("SELECT value FROM flags WHERE name=?", (name,)).fetchone()
        return None if r is None else str(r["value"])

    def stopped(self) -> bool:
        return self.flag(STOP_FLAG) == "1"

    # ------------------------------------------------------------------ usage

    def usage(self, scope: str) -> tuple[dict[str, float], set[str]]:
        """(reserved-or-committed amounts, dimensions with unknown settled cost) for a scope."""
        totals: dict[str, float] = {}
        unknown: set[str] = set()
        rows = self.conn.execute(
            "SELECT r.state, r.amounts_json, c.amounts_json AS actual, c.unknown_json FROM reservations r"
            " JOIN reservation_scopes s ON s.reservation_id = r.reservation_id"
            " LEFT JOIN charges c ON c.reservation_id = r.reservation_id WHERE s.scope=?",
            (scope,),
        ).fetchall()
        for r in rows:
            if r["state"] == "released":
                continue
            src = json.loads(r["actual"]) if r["state"] == "committed" else json.loads(r["amounts_json"])
            for k, v in src.items():
                totals[k] = totals.get(k, 0.0) + float(v)
            if r["unknown_json"]:
                unknown |= set(json.loads(r["unknown_json"]))
        return totals, unknown

    # ------------------------------------------------------------------ reserve / settle / release

    def reserve(
        self,
        scopes: Iterable[str],
        amounts: Mapping[str, float],
        *,
        key: str,
        actor: str,
        job_id: str | None = None,
    ) -> Reservation:
        scopes_t = tuple(sorted(set(scopes)))
        amounts_d = {k: float(v) for k, v in amounts.items()}
        if not scopes_t or not amounts_d:
            raise BudgetDenied("a reservation needs at least one scope and one amount")
        if any(v < 0 for v in amounts_d.values()):
            raise BudgetDenied("negative reservation")
        with write_tx(self.conn):
            row = self.conn.execute("SELECT * FROM reservations WHERE idempotency_key=?", (key,)).fetchone()
            if row is not None:
                got = tuple(
                    r["scope"]
                    for r in self.conn.execute(
                        "SELECT scope FROM reservation_scopes WHERE reservation_id=? ORDER BY scope",
                        (row["reservation_id"],),
                    )
                )
                # review fix: the scopes are part of the request; a different scope set is a conflict
                if json.loads(row["amounts_json"]) != amounts_d or got != scopes_t:
                    raise IdempotencyConflict(f"reservation {key} exists with different amounts or scopes")
                return Reservation(row["reservation_id"], row["state"], got, amounts_d)
            if self.stopped():
                raise BudgetDenied("kill switch active: no new reservations")
            for scope in scopes_t:
                limits = self.limits(scope)
                if limits is None:
                    raise BudgetDenied(f"no budget defined for {scope}: refusing (information missing)")
                used, unknown = self.usage(scope)
                for dim, amt in amounts_d.items():
                    if dim not in limits:
                        raise BudgetDenied(f"{scope} has no limit for {dim}: refusing (information missing)")
                    if dim in self.paid and dim in unknown:
                        raise BudgetDenied(
                            f"{scope}: earlier {dim} cost is unknown; new paid work is refused"
                        )
                    if used.get(dim, 0.0) + amt > limits[dim] + 1e-12:
                        raise BudgetDenied(
                            f"{scope}: {dim} {used.get(dim, 0.0)} + {amt} exceeds {limits[dim]}"
                        )
            rid = "res-" + uuid.uuid4().hex[:16]
            now = self.ledger.now()
            self.conn.execute(
                "INSERT INTO reservations VALUES (?,?,?, 'reserved', ?, ?, ?)",
                (rid, key, json.dumps(amounts_d, sort_keys=True), job_id, now, now),
            )
            for scope in scopes_t:
                self.conn.execute("INSERT INTO reservation_scopes VALUES (?,?)", (rid, scope))
            self.ledger._append_event(
                "reservation",
                rid,
                "reserved",
                actor,
                detail={"scopes": list(scopes_t), "amounts": amounts_d, "key": key},
            )
        return Reservation(rid, "reserved", scopes_t, amounts_d)

    def release(self, reservation_id: str, *, actor: str, reason: str) -> str:
        with write_tx(self.conn):
            row = self.conn.execute(
                "SELECT state FROM reservations WHERE reservation_id=?", (reservation_id,)
            ).fetchone()
            if row is None:
                raise LedgerError(f"unknown reservation {reservation_id}")
            if row["state"] != "reserved":
                return str(row["state"])  # idempotent: committed/released stay as they are
            self.conn.execute(
                "UPDATE reservations SET state='released', updated_at=? WHERE reservation_id=?",
                (self.ledger.now(), reservation_id),
            )
            self.ledger._append_event(
                "reservation", reservation_id, "released", actor, detail={"reason": reason}
            )
        return "released"

    def settle(
        self, reservation_id: str, actual: Mapping[str, float], *, actor: str, unknown: Iterable[str] = ()
    ) -> bool:
        """Record actual usage once. Returns False if it was already settled (no double charge)."""
        with write_tx(self.conn):
            row = self.conn.execute(
                "SELECT state FROM reservations WHERE reservation_id=?", (reservation_id,)
            ).fetchone()
            if row is None:
                raise LedgerError(f"unknown reservation {reservation_id}")
            if row["state"] == "committed":
                return False
            if row["state"] == "released":
                raise LedgerError(f"{reservation_id} was released; it cannot be settled")
            self.conn.execute(
                "INSERT INTO charges VALUES (?,?,?,?)",
                (
                    reservation_id,
                    json.dumps({k: float(v) for k, v in actual.items()}, sort_keys=True),
                    json.dumps(sorted(set(unknown))),
                    self.ledger.now(),
                ),
            )
            self.conn.execute(
                "UPDATE reservations SET state='committed', updated_at=? WHERE reservation_id=?",
                (self.ledger.now(), reservation_id),
            )
            self.ledger._append_event(
                "reservation",
                reservation_id,
                "settled",
                actor,
                detail={"actual": dict(actual), "unknown": sorted(set(unknown))},
            )
        return True

    def state(self, reservation_id: str) -> str:
        r = self.conn.execute(
            "SELECT state FROM reservations WHERE reservation_id=?", (reservation_id,)
        ).fetchone()
        if r is None:
            raise LedgerError(f"unknown reservation {reservation_id}")
        return str(r["state"])


def install_policy_budgets(budget: Budget, root: Path, *, profile: str, session: str = "claude") -> None:
    """Register the caps from contracts/policy/budgets.yaml for a profile and the Claude session."""
    pol = load_budget_policy(root)
    src = f"contracts/policy/budgets.yaml v{pol['version']}"
    budget.set_limits(f"profile:{profile}", pol["profiles"][profile], source=src)
    budget.set_limits(f"session:{session}", pol["dev_loop"]["session"], source=src)


# Agent budgets (G09, ADR-0080). Claude Code keeps the scope it always had (`session:claude`); every other
# agent has `agent:<name>`, and `agents:total` caps all agents together when a person defines it. A scope
# without a limit refuses a paid reservation, so a new agent costs nothing until a person sets its limit.
CLAUDE_SCOPE = "session:claude"
AGENT_SCOPES = {"claude_code": CLAUDE_SCOPE, "claude": CLAUDE_SCOPE}
AGENTS_TOTAL_SCOPE = "agents:total"


def agent_scope(agent: str) -> str:
    return AGENT_SCOPES.get(agent, f"agent:{agent}")


def install_agent_budgets(budget: Budget, root: Path) -> list[str]:
    """Register the agent caps a person wrote in contracts/policy/budgets.yaml (`agents: {per_agent: {<name>:
    {limits}}, total: {limits}}`). Absent: nothing is registered (and a paid call of an agent without a limit
    is refused). Returns the scopes set."""
    pol = load_budget_policy(root)
    section = pol.get("agents") or {}
    src = f"contracts/policy/budgets.yaml v{pol['version']}"
    per_agent = section.get("per_agent") or {}
    scopes: dict[str, str] = {}
    for name in sorted(per_agent):
        scope = agent_scope(str(name))
        if scope == CLAUDE_SCOPE:  # G09 review: owned by `dev_loop.session`, never overwritten from here
            raise ValueError(f"agents.per_agent.{name}: Claude Code's limit is dev_loop.session")
        if scope in scopes.values():
            raise ValueError(f"agents.per_agent.{name}: another name already sets {scope}")
        scopes[str(name)] = scope
    done: list[str] = []
    for name, scope in scopes.items():
        budget.set_limits(scope, _limits(per_agent[name], f"agents.per_agent.{name}"), source=src)
        done.append(scope)
    if section.get("total"):
        budget.set_limits(AGENTS_TOTAL_SCOPE, _limits(section["total"], "agents.total"), source=src)
        done.append(AGENTS_TOTAL_SCOPE)
    return done


def _limits(raw: Any, where: str) -> dict[str, float]:
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"{where}: limits must be a non-empty mapping")
    out: dict[str, float] = {}
    for k, v in raw.items():
        if isinstance(v, bool) or not isinstance(v, int | float):
            raise ValueError(f"{where}.{k}: a limit is a number, not {type(v).__name__}")
        out[str(k)] = float(v)
    return out


def stop_all(ledger: Ledger, budget: Budget, executor: Any, *, actor: str, reason: str) -> dict[str, str]:
    """Kill switch: set the flag, then stop every job that is still active. Ownership is
    verified per process by the executor; anything not provably ours becomes `lost`."""
    budget.set_flag(STOP_FLAG, "1", actor=actor, reason=reason)
    results: dict[str, str] = {}
    for job in ledger.jobs(states=("planned", "reserved", "running")):
        results[job.job_id] = executor.stop_job(job.job_id, reason=f"kill switch: {reason}")
        job = ledger.get_job(job.job_id)  # review fix: decide on the state after stopping, not before
        if not job.reservation_id or budget.state(job.reservation_id) != "reserved":
            continue
        if job.pid is not None:  # it ran: charge the hold
            # work was consumed: charge the full hold (conservative), never silently drop it
            amounts = json.loads(
                ledger.conn.execute(
                    "SELECT amounts_json FROM reservations WHERE reservation_id=?", (job.reservation_id,)
                ).fetchone()["amounts_json"]
            )
            budget.settle(job.reservation_id, amounts, actor=actor)
        else:
            budget.release(job.reservation_id, actor=actor, reason="kill switch")
    return results
