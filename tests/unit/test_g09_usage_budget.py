"""G09-S1: usage and cost of agent calls, and per-agent budgets (ADR-0080, design 20 §3.4).

- after a call whose cost is unknown, the next paid reservation in that agent's scope is refused;
- a cost computed from a price table is recorded with the table's version and digest; nothing is priced
  without a table, and a kind of token the table does not price leaves the cost unknown (never lower);
- each agent has its own scope; an agent without a limit is refused; the all-agents total caps them together;
- records written before G09 (Claude spend runs without an agent or usage) are still read.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
import yaml

from mlops_factory.agents.adapter import AgentRunResult
from mlops_factory.agents.usage import (
    PRICE_TABLE,
    PriceTableError,
    UsageRecord,
    budget_scopes,
    load_price_table,
    settle_call,
    usage_of,
)
from mlops_factory.control.budget import (
    AGENTS_TOTAL_SCOPE,
    Budget,
    BudgetDenied,
    agent_scope,
    install_agent_budgets,
)
from mlops_factory.control.ledger import Ledger
from mlops_factory.report import claude_spend

USD = "llm_usd_estimated"
PROJECT = Path(__file__).resolve().parents[2]


@pytest.fixture
def ledger(tmp_path: Path) -> Iterator[Ledger]:
    with Ledger(tmp_path / "control.sqlite") as led:
        yield led


def _result(agent: str = "codex", **kw: object) -> AgentRunResult:
    base: dict[str, object] = {"agent": agent, "version": "0.172.0", "ok": True, "call_id": "c1"}
    return AgentRunResult.model_validate({**base, **kw})


def _prices(root: Path, models: dict[str, dict[str, float]], version: int = 3) -> None:
    path = root / PRICE_TABLE
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "schema_version": "factory.agent_prices/v1",
        "version": version,
        "source": "test: set by a person on 2026-12-05",
        "models": models,
    }
    path.write_text(yaml.safe_dump(doc), encoding="utf-8")


# ------------------------------------------------------------------ cost sources


def test_a_cli_estimate_is_recorded_as_such() -> None:
    r = _result("claude_code", cost_usd=0.12, cost_unknown=False, cost_source="cli_estimate")
    rec = usage_of(r, model="sonnet")
    assert (rec.usd, rec.source, rec.price_table, rec.cost_known) == (0.12, "cli_estimate", None, True)


def test_without_a_price_table_tokens_alone_are_an_unknown_cost(tmp_path: Path) -> None:
    assert load_price_table(tmp_path) is None
    r = _result(usage={"input_tokens": 1000, "output_tokens": 200})
    rec = usage_of(r, model="gpt-5-codex", prices=None)
    assert (rec.usd, rec.source, rec.cost_known) == (None, "unknown", False)
    assert rec.input_tokens == 1000 and rec.output_tokens == 200


def test_a_price_table_cost_names_its_version_and_digest(tmp_path: Path) -> None:
    _prices(
        tmp_path,
        {
            "codex/m1": {
                "input_per_mtok": 2.0,
                "cached_input_per_mtok": 0.5,
                "output_per_mtok": 10.0,
                "reasoning_per_mtok": 10.0,
            }
        },
    )
    prices = load_price_table(tmp_path)
    assert prices is not None
    usage = {"input_tokens": 1_000_000, "cached_input_tokens": 2_000_000, "output_tokens": 100_000}
    rec = usage_of(_result(usage={**usage, "reasoning_tokens": 50_000}), model="m1", prices=prices)
    assert rec.source == "price_table" and rec.cost_known
    assert rec.usd == pytest.approx(2.0 + 1.0 + 1.0 + 0.5)
    assert rec.price_table is not None and rec.price_table.startswith(f"{PRICE_TABLE} v3 sha256:")
    # another version of the table is another reference
    _prices(tmp_path, {"codex/m1": {"input_per_mtok": 3.0, "output_per_mtok": 10.0}}, version=4)
    prices4 = load_price_table(tmp_path)
    assert prices4 is not None and prices4[1] != prices[1] and " v4 " in prices4[1]


def test_an_unpriced_model_or_token_kind_is_unknown_not_cheaper(tmp_path: Path) -> None:
    _prices(tmp_path, {"codex/m1": {"input_per_mtok": 2.0, "output_per_mtok": 10.0}})
    prices = load_price_table(tmp_path)
    used = {"input_tokens": 10, "output_tokens": 10}
    assert usage_of(_result(usage=used), model="other", prices=prices).source == "unknown"
    assert usage_of(_result(usage=used), model=None, prices=prices).source == "unknown"
    # reasoning tokens used but not priced: unknown, not "free"
    rec = usage_of(_result(usage={**used, "reasoning_tokens": 5}), model="m1", prices=prices)
    assert rec.source == "unknown" and rec.usd is None
    # zero of an unpriced kind is fine
    assert usage_of(_result(usage={**used, "reasoning_tokens": 0}), model="m1", prices=prices).cost_known


def test_a_malformed_price_table_is_an_error_not_ignored(tmp_path: Path) -> None:
    path = tmp_path / PRICE_TABLE
    path.parent.mkdir(parents=True)
    path.write_text("schema_version: factory.agent_prices/v1\nversion: 1\nmodels: {}\n", encoding="utf-8")
    with pytest.raises(PriceTableError):
        load_price_table(tmp_path)  # no source: who set the prices is required
    path.write_text("models: [", encoding="utf-8")
    with pytest.raises(PriceTableError):
        load_price_table(tmp_path)


def test_the_repository_has_no_price_table_until_a_person_writes_one() -> None:
    """Prices are a person's decision (design 20 §3.4): this change ships none."""
    assert not (PROJECT / PRICE_TABLE).exists()


# ------------------------------------------------------------------ budget


def test_after_an_unknown_cost_the_next_paid_call_is_refused(ledger: Ledger) -> None:
    budget = Budget(ledger)
    budget.set_limits(agent_scope("codex"), {USD: 5.0}, source="test")
    budget.set_limits(AGENTS_TOTAL_SCOPE, {USD: 5.0}, source="test")
    scopes = budget_scopes(budget, "codex")
    assert scopes == ("agent:codex", AGENTS_TOTAL_SCOPE)
    res = budget.reserve(scopes, {USD: 0.5}, key="k1", actor="loop")
    rec = usage_of(_result(usage={"input_tokens": 100, "output_tokens": 10}), model="m1")
    assert settle_call(ledger, budget, res.reservation_id, rec, hold_usd=0.5, actor="loop")
    with pytest.raises(BudgetDenied, match="cost is unknown"):
        budget.reserve(scopes, {USD: 0.1}, key="k2", actor="loop")
    # non-paid dimensions are unaffected, and the record is in the ledger with its source
    events = [e for e in ledger.events() if e["entity"] == "agent_usage"]
    assert len(events) == 1 and events[0]["detail"]["source"] == "unknown"
    assert events[0]["detail"]["schema_version"] == "factory.agent_usage/v1"
    # settling twice never charges twice
    assert not settle_call(ledger, budget, res.reservation_id, rec, hold_usd=0.5, actor="loop")


def test_a_known_cost_is_charged_as_used(ledger: Ledger) -> None:
    budget = Budget(ledger)
    budget.set_limits(agent_scope("codex"), {USD: 1.0}, source="test")
    res = budget.reserve(("agent:codex",), {USD: 0.5}, key="k1", actor="loop")
    rec = UsageRecord(agent="codex", agent_version="v", usd=0.2, source="price_table", price_table="t v1 x")
    settle_call(ledger, budget, res.reservation_id, rec, hold_usd=0.5, actor="loop")
    used, unknown = budget.usage("agent:codex")
    assert used[USD] == pytest.approx(0.2) and unknown == set()
    budget.reserve(("agent:codex",), {USD: 0.8}, key="k2", actor="loop")


def test_an_agent_without_a_limit_is_refused(ledger: Ledger) -> None:
    budget = Budget(ledger)
    with pytest.raises(BudgetDenied, match="no budget defined for agent:opencode"):
        budget.reserve(budget_scopes(budget, "opencode"), {USD: 0.01}, key="k", actor="loop")


def test_claude_code_keeps_its_session_scope() -> None:
    assert agent_scope("claude_code") == "session:claude" == agent_scope("claude")
    assert agent_scope("codex") == "agent:codex"


def test_the_total_caps_all_agents_together(ledger: Ledger) -> None:
    budget = Budget(ledger)
    budget.set_limits("agent:codex", {USD: 5.0}, source="test")
    budget.set_limits("session:claude", {USD: 5.0}, source="test")
    budget.set_limits(AGENTS_TOTAL_SCOPE, {USD: 1.0}, source="test")
    assert budget_scopes(budget, "codex") == ("agent:codex", AGENTS_TOTAL_SCOPE)
    budget.reserve(budget_scopes(budget, "codex"), {USD: 0.7}, key="a", actor="loop")
    with pytest.raises(BudgetDenied, match="agents:total"):
        budget.reserve(budget_scopes(budget, "claude_code"), {USD: 0.5}, key="b", actor="loop")


def test_agent_limits_come_from_the_persons_policy(tmp_path: Path, ledger: Ledger) -> None:
    pol = yaml.safe_load((PROJECT / "contracts/policy/budgets.yaml").read_text(encoding="utf-8"))
    root = tmp_path / "proj"
    (root / "contracts/policy").mkdir(parents=True)
    budget = Budget(ledger)
    # today's policy has no agent section: nothing is registered, so other agents stay refused
    (root / "contracts/policy/budgets.yaml").write_text(yaml.safe_dump(pol), encoding="utf-8")
    assert install_agent_budgets(budget, root) == []
    pol["agents"] = {"per_agent": {"codex": {USD: 1.0}}, "total": {USD: 3.0}}
    (root / "contracts/policy/budgets.yaml").write_text(yaml.safe_dump(pol), encoding="utf-8")
    assert install_agent_budgets(budget, root) == ["agent:codex", AGENTS_TOTAL_SCOPE]
    assert budget.limits("agent:codex") == {USD: 1.0}


# ------------------------------------------------------------------ the spend report, old and new records


def test_old_spend_records_still_read_as_claude_runs(ledger: Ledger) -> None:
    budget = Budget(ledger)
    claude_spend.install_cap(budget)
    hold = claude_spend.reserve(ledger, budget, label="L01", estimate_usd=0.5, key="k0", actor="main")
    claude_spend.settle(ledger, budget, hold, used_usd=0.3, model="m", run_ref="r", actor="main")
    # a record written before G09 has no agent and no usage
    events = [e for e in ledger.events() if e["entity"] == claude_spend.ENTITY and e["kind"] == "settled"]
    assert "agent" not in events[0]["detail"] and "usage" not in events[0]["detail"]
    s = claude_spend.summary(ledger, budget)
    assert s["runs"] == [
        {"label": "L01", "model": "m", "run_ref": "r", "used_usd_estimated": 0.3, "cost_known": True}
    ]
    assert s["note"] == "estimates reported by the Claude CLI client, not billed amounts"


def test_a_codex_spend_run_is_capped_and_keeps_its_usage(ledger: Ledger) -> None:
    budget = Budget(ledger)
    with pytest.raises(claude_spend.SpendRefused, match=r"at most 1\.0"):
        claude_spend.install_cap(budget, 2.0, agent="codex")
    with pytest.raises(claude_spend.SpendRefused, match="no person's decision"):
        claude_spend.install_cap(budget, agent="opencode")
    claude_spend.install_cap(budget, agent="codex")
    assert budget.limits("report:codex") == {USD: 1.0}
    hold = claude_spend.reserve(
        ledger, budget, label="G07-fixture", estimate_usd=0.2, key="c1", actor="main", agent="codex"
    )
    rec = usage_of(_result(usage={"input_tokens": 900, "output_tokens": 50}), model="m1")
    claude_spend.settle(
        ledger, budget, hold, used_usd=rec.usd, model="m1", run_ref="fixture", actor="main", usage=rec
    )
    s = claude_spend.summary(ledger, budget, agent="codex")
    assert s["cap_usd_estimated"] == 1.0 and s["unknown_cost"] == [USD]
    assert s["runs"][0]["cost_source"] == "unknown" and s["runs"][0]["cost_known"] is False
    # the Claude summary does not mix in the codex run
    assert claude_spend.summary(ledger, budget)["runs"] == []
    assert "tasks/G09.yaml" in claude_spend.AGENT_CAPS["codex"][1]
    # after the unknown cost, the next paid codex run is refused
    with pytest.raises(claude_spend.SpendRefused, match="unknown"):
        claude_spend.reserve(
            ledger, budget, label="x", estimate_usd=0.1, key="c2", actor="main", agent="codex"
        )


def test_claude_code_tokens_are_named_as_in_the_record() -> None:
    from mlops_factory.agents.claude_code_adapter import _usage

    out = _usage(
        '{"usage": {"input_tokens": 5, "cache_read_input_tokens": 7, "cache_creation_input_tokens": 3,'
        ' "output_tokens": 2, "service_tier": "standard"}}'
    )
    assert out == {"input_tokens": 5, "cached_input_tokens": 7, "cache_write_tokens": 3, "output_tokens": 2}
    assert _usage("not json") is None and _usage('{"result": "x"}') is None


# ------------------------------------------------------------------ G09 review


@pytest.mark.parametrize(
    "usage",
    [
        {"output_tokens": 1000},  # input missing: not "free input"
        {"input_tokens": 1000},
        {"input_tokens": 1000, "output_tokens": 10, "other:server_tool_use": 50},
        {"input_tokens": 1000, "output_tokens": 10, "reasoning_output_tokens": 900_000},
    ],
)
def test_a_partial_or_unknown_token_report_is_never_priced(tmp_path: Path, usage: dict[str, int]) -> None:
    _prices(
        tmp_path, {"codex/m1": {"input_per_mtok": 2.0, "output_per_mtok": 10.0, "reasoning_per_mtok": 10.0}}
    )
    rec = usage_of(_result(usage=usage), model="m1", prices=load_price_table(tmp_path))
    assert rec.source == "unknown" and rec.usd is None


def test_a_tiny_price_table_cost_is_never_rounded_to_free(tmp_path: Path) -> None:
    _prices(tmp_path, {"codex/m1": {"input_per_mtok": 0.01, "output_per_mtok": 0.01}})
    rec = usage_of(
        _result(usage={"input_tokens": 1, "output_tokens": 1}), model="m1", prices=load_price_table(tmp_path)
    )
    assert rec.source == "price_table" and rec.usd is not None and rec.usd > 0


def test_the_spend_settlement_follows_the_usage_record(ledger: Ledger) -> None:
    budget = Budget(ledger)
    claude_spend.install_cap(budget, agent="codex")
    hold = claude_spend.reserve(
        ledger, budget, label="x", estimate_usd=0.2, key="c1", actor="m", agent="codex"
    )
    unknown = UsageRecord(agent="codex", agent_version="v", source="unknown")
    with pytest.raises(ValueError, match="disagrees"):
        claude_spend.settle(
            ledger, budget, hold, used_usd=0.0, model="m", run_ref="r", actor="m", usage=unknown
        )
    claude_spend.settle(ledger, budget, hold, used_usd=None, model="m", run_ref="r", actor="m", usage=unknown)
    s = claude_spend.summary(ledger, budget, agent="codex")
    assert s["unknown_cost"] == [USD] and s["held_or_used_usd_estimated"] == pytest.approx(0.2)


@pytest.mark.parametrize(
    "agents",
    [
        {"per_agent": {"claude": {USD: 50.0}}},
        {"per_agent": {"claude_code": {USD: 50.0}}},
        {"per_agent": {"codex": {USD: True}}},
        {"per_agent": {"codex": {USD: "3"}}},
        {"per_agent": {"codex": {}}},
    ],
)
def test_the_agent_policy_cannot_raise_claudes_cap_or_hold_non_numbers(
    tmp_path: Path, ledger: Ledger, agents: dict[str, object]
) -> None:
    pol = yaml.safe_load((PROJECT / "contracts/policy/budgets.yaml").read_text(encoding="utf-8"))
    root = tmp_path / "proj"
    (root / "contracts/policy").mkdir(parents=True)
    (root / "contracts/policy/budgets.yaml").write_text(
        yaml.safe_dump({**pol, "agents": agents}), encoding="utf-8"
    )
    budget = Budget(ledger)
    budget.set_limits("session:claude", {USD: 10.0}, source="dev_loop.session")
    with pytest.raises(ValueError):
        install_agent_budgets(budget, root)
    assert budget.limits("session:claude") == {USD: 10.0}


def test_another_agent_needs_the_total_to_be_set(ledger: Ledger) -> None:
    budget = Budget(ledger)
    budget.set_limits("agent:codex", {USD: 5.0}, source="test")
    with pytest.raises(BudgetDenied, match="no budget defined for agents:total"):
        budget.reserve(budget_scopes(budget, "codex"), {USD: 0.1}, key="k", actor="loop")
    # Claude Code's loop is unchanged until a person sets the total
    assert budget_scopes(budget, "claude_code") == ("session:claude",)


def test_an_unknown_cost_is_charged_the_whole_reservation(ledger: Ledger) -> None:
    budget = Budget(ledger)
    budget.set_limits("agent:codex", {USD: 5.0}, source="test")
    res = budget.reserve(("agent:codex",), {USD: 0.5}, key="k1", actor="loop")
    rec = UsageRecord(agent="codex", agent_version="v", source="unknown")
    settle_call(ledger, budget, res.reservation_id, rec, hold_usd=0.0, actor="loop")
    used, unknown = budget.usage("agent:codex")
    assert used[USD] == pytest.approx(0.5) and unknown == {USD}


def test_claude_usage_keeps_billable_kinds_it_cannot_name() -> None:
    from mlops_factory.agents.claude_code_adapter import _usage

    out = _usage(
        '{"usage": {"input_tokens": 5, "output_tokens": 2, "server_tool_use": {"web_search_requests": 3}}}'
    )
    assert out == {"input_tokens": 5, "output_tokens": 2, "other:server_tool_use": 3}
