"""G14-S2: the user documents and the loop's choices state which agents are supported at which tier and what
is not possible, and say it the way the code decides it (ADR-0082, design 20 §4).

The tier each agent may run is computed here from its adapter's capabilities (no recorded canary, as in this
repository), not copied from the documents: a document that claims more than the code allows fails.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from mlops_factory.agents import adapter as ad
from mlops_factory.agents import codex, opencode
from mlops_factory.agents.claude_code_adapter import capabilities_of as claude_caps
from mlops_factory.harness.claude_adapter import OPTIONAL_FLAGS, REQUIRED_FLAGS

ROOT = Path(__file__).resolve().parents[2]
DOCS = (
    "README.md",
    "MLOPS_FACTORY.md",
    "docs/user/guides/getting-started.md",
    "docs/user/guides/advanced.md",
)
HELD = ad.Boundary(prefix=(), env={}, holds=True)
CALL = ad.AgentCall(prompt="p", output_schema={"type": "object"})


def _allowed(caps: ad.AgentCapabilities, requires: frozenset[ad.Capability] = frozenset()) -> list[str]:
    return [t for t in ("T1", "T2", "T3") if ad.refusal(caps, CALL, t, HELD, requires) is None]  # type: ignore[arg-type]


def test_the_code_allows_what_the_table_says() -> None:
    """Claude Code reaches T2 and T3 (under a boundary); Codex and OpenCode reach no tier above T0 here."""
    assert _allowed(claude_caps("claude", "v", frozenset(REQUIRED_FLAGS + OPTIONAL_FLAGS))) == ["T2", "T3"]
    cx = codex.capabilities_of("codex", "codex-cli 0.172.0", frozenset(codex.REQUIRED_FLAGS), hook_ok=False)
    assert _allowed(cx) == []
    assert not codex.hook_verified(ROOT, "codex-cli 0.172.0")
    oc = opencode.capabilities_of("opencode", "1.0.0", frozenset({"--format"}), hook_ok=False)
    assert _allowed(oc, opencode.OpenCodeAdapter.requires) == []
    # and without the OS boundary OpenCode reaches nothing, even with a recorded plugin canary
    oc_ok = opencode.capabilities_of("opencode", "1.0.0", frozenset({"--format"}), hook_ok=True)
    assert [
        t
        for t in ("T1", "T2", "T3")
        if ad.refusal(oc_ok, CALL, t, None, opencode.OpenCodeAdapter.requires) is None
    ] == []  # type: ignore[arg-type]


def _table(text: str) -> dict[str, str]:
    i = text.index("## 使えるエージェントと段")
    rows = {}
    for line in text[i:].splitlines()[1:]:
        if line.startswith("## "):
            break
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 3 and cells[0] not in ("agent", "---"):
            rows[cells[0]] = cells[1]
    return rows


@pytest.mark.parametrize("path", DOCS)
def test_each_user_document_states_the_agents_and_their_tiers(path: str) -> None:
    text = (ROOT / path).read_text(encoding="utf-8")
    rows = _table(text)
    assert set(rows) == {"Claude Code", "OpenAI Codex", "OpenCode"}, rows
    assert rows["Claude Code"].startswith("T0〜T3")
    for agent in ("OpenAI Codex", "OpenCode"):
        assert rows[agent].startswith("T0だけ") and "助言" in rows[agent], (path, agent)
    assert "sandboxではない" in rows["OpenCode"] and "未確認" in rows["OpenAI Codex"]
    # what is not possible, said once in each document
    assert "提案（T1）・限定loop（T2）・並列（T3）を任せられない" in text
    # the guides it points to exist
    for link in re.findall(r"\]\(([^)]*guides/agents/[a-z]+\.md)\)", text):
        assert (ROOT / Path(path).parent / link).resolve().is_file(), link


@pytest.mark.parametrize("path", DOCS)
def test_no_document_claims_another_agent_runs_a_loop(path: str) -> None:
    text = (ROOT / path).read_text(encoding="utf-8")
    for claim in (
        "CodexでT2",
        "OpenCodeでT2",
        "Codexに限定loopを任せられる",
        "OpenCodeに限定loopを任せられる",
    ):
        assert claim not in text


def test_the_loop_cli_offers_the_agents_and_the_isolation() -> None:
    from mlops_factory.loops.dev import _parser

    args = _parser().parse_args(["run", "T01", "--agent", "codex", "--isolation", "worktree"])
    assert (args.agent, args.isolation) == ("codex", "worktree")
    assert _parser().parse_args(["run", "T01"]).agent == "claude"
    with pytest.raises(SystemExit):
        _parser().parse_args(["run", "T01", "--agent", "gemini"])


def test_the_guides_say_what_is_unverified() -> None:
    for name in ("codex", "opencode"):
        text = (ROOT / "docs/user/guides/agents" / f"{name}.md").read_text(encoding="utf-8")
        assert "未確認" in text and "real_" + name in text
