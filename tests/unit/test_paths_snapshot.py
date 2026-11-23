"""B01: project boundary detection and source snapshot rules."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from mlops_factory.paths import ProjectRootError, find_project_root
from mlops_factory.snapshot import exclusion_reason, take_snapshot

MARKER = '[project]\nname = "x"\n[tool.mlops-factory]\nroot = true\n'


def _project(tmp_path: Path) -> Path:
    root = tmp_path / "proj"
    (root / "src" / "deep").mkdir(parents=True)
    (root / "pyproject.toml").write_text(MARKER)
    return root


def test_root_found_from_nested_cwd(tmp_path: Path) -> None:
    root = _project(tmp_path)
    assert find_project_root(root / "src" / "deep", use_env=False) == root.resolve()


def test_parent_pyproject_without_marker_is_not_a_root(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "parent"\n')
    child = tmp_path / "child"
    child.mkdir()
    with pytest.raises(ProjectRootError):
        find_project_root(child, use_env=False)


def test_nearest_marked_root_wins_over_parent(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(MARKER)
    inner = _project(tmp_path)
    assert find_project_root(inner / "src", use_env=False) == inner.resolve()


def test_env_root_must_carry_marker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FACTORY_PROJECT_ROOT", str(tmp_path))
    with pytest.raises(ProjectRootError):
        find_project_root()


@pytest.mark.parametrize(
    ("rel", "reason"),
    [
        (".env", "secret"),
        ("config/.env.local", "secret"),
        ("keys/server.pem", "secret"),
        (".factory/control.sqlite", "runtime-state"),
        ("src/mlops_factory/__pycache__/x.pyc", "cache"),
        (".vscode/settings.json", "editor-local"),
        (".claude/settings.local.json", "editor-local"),
        ("data/raw/a.csv", "data"),
        ("fixtures/anomaly/small.csv", None),
        ("src/mlops_factory/paths.py", None),
        ("assets/models.yaml", None),
    ],
)
def test_exclusion_reasons(rel: str, reason: str | None) -> None:
    assert exclusion_reason(rel) == reason


def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)


def test_snapshot_lists_untracked_and_records_exclusions(tmp_path: Path) -> None:
    root = _project(tmp_path)
    _git(root, "init", "-q")
    (root / "src" / "a.py").write_text("print(1)\n")
    (root / ".vscode").mkdir()
    (root / ".vscode" / "settings.json").write_text("{}")
    (root / ".env").write_text("TOKEN=abc")
    (root / ".gitignore").write_text("ignored.txt\n")
    (root / "ignored.txt").write_text("x")
    snap = take_snapshot(root)
    paths = {f["path"] for f in snap.files}
    excluded = {e["path"]: e["reason"] for e in snap.excluded}
    assert "src/a.py" in paths  # untracked but not ignored -> included
    assert excluded[".vscode/settings.json"] == "editor-local"
    assert excluded[".env"] == "secret"
    assert "ignored.txt" not in paths and excluded["ignored.txt"] == "git-ignored"  # listed, not hashed
    assert snap.git_head is None and snap.git_dirty is True
    # Digest is stable and content-sensitive
    d1 = take_snapshot(root).digest
    assert d1 == snap.digest
    (root / "src" / "a.py").write_text("print(2)\n")
    assert take_snapshot(root).digest != d1


def test_snapshot_restricted_to_project_inside_parent_git(tmp_path: Path) -> None:
    _git(tmp_path, "init", "-q")
    (tmp_path / "outside.py").write_text("x = 1\n")
    root = _project(tmp_path)
    (root / "inside.py").write_text("y = 2\n")
    snap = take_snapshot(root)
    paths = {f["path"] for f in snap.files}
    assert "inside.py" in paths
    assert not any("outside" in p for p in paths)


def test_snapshot_records_nested_repos_ignored_files_and_symlink_targets(tmp_path: Path) -> None:
    root = _project(tmp_path)
    _git(root, "init", "-q")
    (root / "a.py").write_text("x = 1\n")
    (root / "credentials.py").write_text("def load(): ...\n")  # source, not a secret
    nested = root / "vendor_repo"
    nested.mkdir()
    _git(nested, "init", "-q")
    (nested / "n.py").write_text("y = 1\n")
    (root / ".gitignore").write_text("build/\n")
    (root / "build").mkdir()
    (root / "build" / "out.bin").write_text("z")
    (root / "link").symlink_to("a.py")
    snap = take_snapshot(root)
    files = {f["path"]: f for f in snap.files}
    excluded = {e["path"]: e["reason"] for e in snap.excluded}
    assert "credentials.py" in files
    assert excluded.get("vendor_repo/") == "nested-repo"
    assert excluded.get("build/") == "git-ignored"
    assert files["link"]["symlink_target"] == "a.py"
    before = snap.digest
    (root / "link").unlink()
    (root / "link").symlink_to("credentials.py")
    assert take_snapshot(root).digest != before  # re-pointing a link changes the digest
