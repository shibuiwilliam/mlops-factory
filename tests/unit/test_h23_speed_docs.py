"""H23: the runbook and the implementer definition describe the lane flow of ADR-0089, and the results
report states the conditions of its measurements. Text checks only; the behaviour is tested by H19-H22."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNBOOK = ROOT / "docs/dev/runbooks/parallel-development.md"
AGENT = ROOT / ".claude/agents/factory-implementer.md"
RESULTS = ROOT / "docs/dev/report/m23-results.md"


def test_the_runbook_describes_lanes_the_rerun_and_the_edit_loop_with_their_limits() -> None:
    text = RUNBOOK.read_text(encoding="utf-8")
    for phrase in (
        "factory verify <ID> --lane",
        "factory task done <ID> --at <rev>",
        "FACTORY_LANES_DIR",
        "`.factory/operator/`",
        "make test-changed DIRECT=1",
        "cli/commands/",
        "直列で1回",
        "10件以下",
        "検証ではない",
        "取りこぼす",
        "限界",
    ):
        assert phrase in text, phrase


def test_the_implementer_definition_sends_verification_to_the_orchestrator_lane() -> None:
    text = AGENT.read_text(encoding="utf-8")
    assert "factory verify <ID> --lane" in text
    assert "make test-changed DIRECT=1" in text
    assert "Do not run `factory verify`" in text
    assert "cli/commands/" in text


def test_the_results_report_states_conditions_with_its_numbers() -> None:
    text = RESULTS.read_text(encoding="utf-8")
    for phrase in ("変更前の実測", "変更後の実測", "load average", "目安", "-n 14", "-n 8"):
        assert phrase in text, phrase
