"""G11-S1: one instruction source, a file per agent (ADR-0080, design 20 §3.1).

The generated files equal what the canon gives; a hand edit makes `factory agents render --check` fail;
AGENTS.md stays under 16 KiB and CLAUDE.md within 120 lines.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mlops_factory.agents import render

ROOT = Path(__file__).resolve().parents[2]


def _copy(tmp_path: Path) -> Path:
    root = tmp_path / "proj"
    (root / Path(render.SOURCE).parent).mkdir(parents=True)
    shutil.copy2(ROOT / render.SOURCE, root / render.SOURCE)
    for path in (*render.TARGETS.values(), render.MANIFEST):
        shutil.copy2(ROOT / path, root / path)
    for path in render.EXTRA:
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / path, root / path)
    return root


def test_the_committed_files_are_what_the_canon_gives() -> None:
    assert render.check(ROOT) == []
    files = render.render(ROOT)
    for path in ("CLAUDE.md", "AGENTS.md", *render.EXTRA):
        assert (ROOT / path).read_text(encoding="utf-8") == files[path], path


def test_the_limits_hold() -> None:
    files = render.render(ROOT)
    assert len(files["CLAUDE.md"].splitlines()) <= render.MAX_CLAUDE_MD_LINES == 120
    assert len(files["AGENTS.md"].encode("utf-8")) < render.MAX_AGENTS_MD_BYTES == 16 * 1024
    assert render.limits(files) == []


@pytest.mark.parametrize("path", ["CLAUDE.md", "AGENTS.md"])
def test_a_hand_edit_makes_the_check_fail(tmp_path: Path, path: str) -> None:
    root = _copy(tmp_path)
    assert render.check(root) == []
    target = root / path
    target.write_text(target.read_text(encoding="utf-8") + "\nhand-written line\n", encoding="utf-8")
    problems = render.check(root)
    assert problems == [
        f"{path} differs from {render.SOURCE}: edit the source, then run `factory agents render`"
    ]
    # rendering never discards the hand edit silently (G11 review): it refuses unless forced
    with pytest.raises(render.RenderError, match="edited by hand"):
        render.write(root)
    assert "hand-written line" in target.read_text(encoding="utf-8")
    assert render.write(root, force=True) == [path] and render.check(root) == []


def test_a_missing_file_makes_the_check_fail(tmp_path: Path) -> None:
    root = _copy(tmp_path)
    (root / "AGENTS.md").unlink()
    assert render.check(root) == ["AGENTS.md is missing: run `factory agents render`"]


def test_the_cli_check_exits_nonzero_on_a_difference(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mlops_factory.cli import main as cli

    root = _copy(tmp_path)
    monkeypatch.setattr(cli, "_root", lambda: root)
    assert CliRunner().invoke(cli.app, ["agents", "render", "--check"]).exit_code == 0
    (root / "CLAUDE.md").write_text("changed\n", encoding="utf-8")
    out = CliRunner().invoke(cli.app, ["agents", "render", "--check"])
    assert out.exit_code != 0 and "CLAUDE.md differs" in out.output
    assert (root / "CLAUDE.md").read_text(encoding="utf-8") == "changed\n"  # --check writes nothing
    assert CliRunner().invoke(cli.app, ["agents", "render"]).exit_code != 0  # a hand edit: refused
    assert CliRunner().invoke(cli.app, ["agents", "render", "--force"]).exit_code == 0
    assert render.check(root) == []
    (root / render.SOURCE).unlink()
    out = CliRunner().invoke(cli.app, ["agents", "render", "--check"])
    assert out.exit_code != 0 and "cannot be rendered" in out.output


def test_a_canon_that_breaks_a_limit_is_refused(tmp_path: Path) -> None:
    root = _copy(tmp_path)
    src = root / render.SOURCE
    src.write_text(
        src.read_text(encoding="utf-8") + "<!-- for: agents_md -->\n" + "x" * 5000 + "\n<!-- end -->\n"
    )
    with pytest.raises(render.RenderError, match=r"AGENTS\.md has"):
        render.write(root)
    src.write_text(src.read_text(encoding="utf-8") + "<!-- for: claude_md -->\nmore\n<!-- end -->\n")
    assert any("CLAUDE.md has" in p for p in render.check(root))


@pytest.mark.parametrize(
    "bad",
    [
        "<!-- for: claude_md -->\nx\n",  # not closed
        "<!-- end -->\n",  # closed without opening
        "<!-- for: claude_md -->\n<!-- for: agents_md -->\n<!-- end -->\n<!-- end -->\n",  # nested
        "<!-- for: gemini_md -->\nx\n<!-- end -->\n",  # unknown target
        "<!-- for:claude_md -->\nx\n<!-- end -->\n",  # malformed
    ],
)
def test_a_malformed_canon_is_an_error(tmp_path: Path, bad: str) -> None:
    root = _copy(tmp_path)
    (root / render.SOURCE).write_text(bad, encoding="utf-8")
    with pytest.raises(render.RenderError):
        render.render(root)


def test_each_file_gets_its_own_blocks() -> None:
    files = render.render(ROOT)
    claude, agents = files["CLAUDE.md"], files["AGENTS.md"]
    assert claude.startswith("# MLOps Factory — Claude Code向け開発契約")
    assert agents.startswith("# MLOps Factory — 開発契約（OpenAI Codex・OpenCode向け）")
    # Claude Code's subagents and the milestone notes are not in AGENTS.md; the shared contract is in both
    assert (
        ".claude/agents/factory-implementer.md" in claude
        and ".claude/agents/factory-implementer.md" not in agents
    )
    assert "## 8. M9" in claude and "## 8. M9" not in agents
    for shared in ("## 3. 常に守る制約（要約）", "`real_codex`", "## 6. 開発用と利用用の分離"):
        assert shared in claude and shared in agents
    assert "<!-- for:" not in claude + agents and "<!-- end -->" not in claude + agents
    assert "未確認" in agents and "factory agents render" in agents


# ------------------------------------------------------------------ G11 review


def test_a_canon_change_renders_without_force(tmp_path: Path) -> None:
    root = _copy(tmp_path)
    src = root / render.SOURCE
    src.write_text(
        src.read_text(encoding="utf-8").replace("設計日：2026-11-14。", "設計日：2026-11-14（改）。")
    )
    assert set(render.write(root)) == {"CLAUDE.md", "AGENTS.md", render.MANIFEST}
    assert render.check(root) == []


def test_line_endings_are_compared_byte_for_byte(tmp_path: Path) -> None:
    root = _copy(tmp_path)
    p = root / "CLAUDE.md"
    p.write_bytes(p.read_bytes().replace(b"\n", b"\r\n"))
    assert any("CLAUDE.md differs" in x for x in render.check(root))


@pytest.mark.parametrize("bad", ["../escaped.txt", "/abs.txt", "a/../../b.txt", ""])
def test_a_generated_path_stays_inside_the_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad: str
) -> None:
    root = _copy(tmp_path)
    monkeypatch.setitem(render.EXTRA, bad, lambda _r: "x")
    with pytest.raises(render.RenderError):
        render.write(root, force=True)
    assert not (tmp_path / "escaped.txt").exists()


def test_a_generated_file_is_never_written_through_a_link(tmp_path: Path) -> None:
    root = _copy(tmp_path)
    outside = tmp_path / "outside.md"
    outside.write_text("keep\n")
    (root / "AGENTS.md").unlink()
    (root / "AGENTS.md").symlink_to(outside)
    with pytest.raises(render.RenderError, match="symbolic link"):
        render.write(root, force=True)
    assert outside.read_text() == "keep\n"


def test_agents_md_states_what_is_not_enforced() -> None:
    """G11 review: it must not claim that Codex/OpenCode sessions refuse a person's operations."""
    agents = render.render(ROOT)["AGENTS.md"]
    assert "agentのsessionでは拒否される" not in agents
    assert "助言であり、保護pathへの書込みも`task done`も止めるものは無い" in agents
    assert "人の操作者tokenを要する" in agents and "検出されない" in agents
    for rule in ("受入評価を実行しない", "xgboost・lightgbmをimportしない", "/api/operations"):
        assert rule in agents
    claude = render.render(ROOT)["CLAUDE.md"]
    assert "このファイルは`factory agents render`の生成物" in claude.splitlines()[2]
