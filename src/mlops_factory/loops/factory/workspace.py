"""Throwaway projects for factory runs (L03): one per run, built like `testing.kits.loops.make_project`.

A run's project is the task's starting files and task definition on top of the *harness layer*: the
files the H04 loop pins and needs (`.claude` settings, loop settings, hook script, agent definitions,
CLAUDE.md, the budget and operations policies, the G02 evaluator members and the loop's prompt
template), copied from this checkout. Every run of a task therefore starts from the same files; the
harness version only changes the loop's configuration (`loop_config`).

Each project is its own git repository (`git init` and one commit of the starting files with a fixed
identity and date, so every run of a task starts from the same commit). Projects live under the main
project's `.factory/runtime/factory_loop/`, which a checkout ignores. Without a repository of their own,
git would answer for the enclosing checkout: `git ls-files` there lists nothing (an empty source
snapshot, so the diff and "sources unchanged since verify" checks pass vacuously), and a Claude call's
`git status/stash/checkout/commit` would act on the real repository. With `proj/.git`, discovery stops at
the project for the harness and for the Claude child alike (whose environment is the adapter's
`safe_env`; nothing has to be passed to it). `git_state` digests the repository's configuration and
local excludes; the scorer refuses a run whose repository was redirected or re-configured (ADR-0056).

What this does not stop: a process in the project can still name other paths explicitly (`../`,
`git -C <path>`). The loop's sandbox settings (`.claude/loop-settings.json`) deny the listed paths
relative to the project (`./.factory`, `./tasks`, ...), not the main project's; per the Claude Code
sandbox documentation Bash writes are confined to the working directory, and reads outside it are not
denied by these settings (not exercised here: no real Claude ran).
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import yaml

from mlops_factory.evaluation.bundle import evaluator_files, loading_files, package_root
from mlops_factory.layout import PLAN_DIR

PROJECT = "proj"
TEMPLATE = "src/mlops_factory/loops/prompts/dev_task.md"
COPIES = (
    ".claude/settings.json",
    ".claude/loop-settings.json",
    ".claude/hooks/factory_hook.sh",
    "CLAUDE.md",
    "contracts/policy/budgets.yaml",
    "contracts/policy/operations.yaml",
)
POLL_SECONDS = 0.1
KILL_GRACE_SECONDS = 2.0
GITIGNORE = "/.factory/\n__pycache__/\n"
GIT_IDENTITY = {
    "GIT_AUTHOR_NAME": "factory-loop",
    "GIT_AUTHOR_EMAIL": "factory-loop@localhost",
    "GIT_AUTHOR_DATE": "2026-01-01T00:00:00Z",
    "GIT_COMMITTER_NAME": "factory-loop",
    "GIT_COMMITTER_EMAIL": "factory-loop@localhost",
    "GIT_COMMITTER_DATE": "2026-01-01T00:00:00Z",
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_CONFIG_GLOBAL": "/dev/null",
}


class WorkspaceError(RuntimeError):
    """A run project could not be set up as its own repository."""


def _git(root: Path, *args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    """git in `root` with the snapshot's command-line overrides (H08: no fsmonitor, hooks or untracked
    cache). The default environment has no GIT_* variable of the caller and no system or global
    configuration; `env` (e.g. Claude's, for `toplevel`) replaces it as given."""
    from mlops_factory.snapshot import GIT_CONFIG_OVERRIDES

    git = shutil.which("git")
    if git is None:
        raise WorkspaceError("git is required for run projects")
    base = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    overrides = [a for setting in GIT_CONFIG_OVERRIDES for a in ("-c", setting)]
    return subprocess.run(
        [git, "--no-pager", *overrides, *args],
        cwd=root,
        env=env if env is not None else {**base, **GIT_IDENTITY},
        capture_output=True,
        text=True,
        timeout=60,
    )


def _init_repository(root: Path) -> None:
    """`git init` without templates (no hooks) and one commit of the starting files."""
    steps = (
        ("init", "-q", "--template=", "."),
        ("add", "-A"),
        (
            "-c",
            "commit.gpgsign=false",
            "-c",
            "core.hooksPath=.git/no-hooks",
            "commit",
            "-q",
            "--no-verify",
            "-m",
            "factory-loop: starting files",
        ),
    )
    for args in steps:
        proc = _git(root, *args)
        if proc.returncode != 0:
            raise WorkspaceError(f"git {args[0] if args[0] != '-c' else 'commit'} failed ({proc.returncode})")


def init_repository(root: Path) -> None:
    """Make `root` its own repository with one commit of its files (as `build` does)."""
    _init_repository(root)


def head(root: Path) -> str | None:
    proc = _git(root, "rev-parse", "HEAD")
    return proc.stdout.strip() if proc.returncode == 0 else None


GIT_CONTROL = ("config", "commondir", "gitdir", "info", "hooks", "objects/info", "modules", "worktrees")
"""What in a repository configures git or adds code or objects to it (not the index, refs or objects,
which normal git use changes)."""


def git_state(root: Path) -> str:
    """Digest of the run repository's control files (`GIT_CONTROL`: config, hooks, info, alternates,
    ...). Read as files, without running git: a changed config can make git run code
    (`core.fsmonitor`, hooks), so a repository whose state differs is never handed to git again."""
    from mlops_factory.canonical import digest_bytes, digest_json

    git = root / ".git"
    out: dict[str, str | None] = {".git": "dir" if git.is_dir() and not git.is_symlink() else "other"}
    if out[".git"] == "dir":
        for rel in GIT_CONTROL:
            p = git / rel
            if p.is_symlink():
                out[rel] = "symlink:" + os.readlink(p)
            elif p.is_file():
                out[rel] = digest_bytes(p.read_bytes())
            elif p.is_dir():
                for dirpath, dirs, files in os.walk(p):
                    dirs.sort()
                    for name in sorted(files):
                        f = Path(dirpath, name)
                        key = f.relative_to(git).as_posix()
                        out[key] = (
                            "symlink:" + os.readlink(f) if f.is_symlink() else digest_bytes(f.read_bytes())
                        )
    return digest_json(out)


def tampered(root: Path, pinned_state: str | None) -> bool:
    """The run repository's control files differ from the build (file reads only, no git)."""
    return pinned_state is not None and git_state(root) != pinned_state


WALK_SKIP = frozenset({".git", ".factory", "__pycache__"})


def walk_files(root: Path) -> list[str]:
    """Every file in the project by walking it (not git: ignore rules cannot hide anything here)."""
    out: list[str] = []
    for dirpath, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in WALK_SKIP)
        for name in sorted(files):
            out.append(Path(dirpath, name).relative_to(root).as_posix())
    return out


def toplevel(root: Path, env: dict[str, str]) -> str | None:
    """Where git's discovery lands from the project's directory with `env` (None: no repository)."""
    proc = _git(root, "rev-parse", "--show-toplevel", env=env)
    return proc.stdout.strip() if proc.returncode == 0 else None


def contained(root: Path, pinned_state: str | None) -> bool:
    """The project is still its own repository, as built, for the environment Claude gets. The
    control files are compared first; git is run only on an untouched repository."""
    from mlops_factory.harness.claude_adapter import safe_env

    if tampered(root, pinned_state):
        return False
    top = toplevel(root, safe_env({"FACTORY_CLAUDE_CHILD": "1"}))
    return top is not None and Path(top).resolve() == root.resolve()


def repo_root() -> Path:
    return package_root().parents[1]


def layer_sources() -> dict[str, Path]:
    """{project-relative path: source file} of the harness layer copied into every project."""
    repo = repo_root()
    out: dict[str, Path] = {rel: repo / rel for rel in COPIES}
    for agent in sorted((repo / ".claude" / "agents").glob("*.md")):
        out[f".claude/agents/{agent.name}"] = agent
    for member, path in (evaluator_files(package_root()) | loading_files(package_root())).items():
        out[f"src/mlops_factory/{member}"] = path
    out[TEMPLATE] = package_root() / "loops" / "prompts" / "dev_task.md"
    return out


FIXED_FILES = ("pyproject.toml", ".gitignore", f"{PLAN_DIR}/m0.md")


def project_paths(task: Any) -> frozenset[str]:
    """Every file a freshly built project of `task` has (before the loop or Claude ran)."""
    return frozenset({*layer_sources(), *task.files, *FIXED_FILES, f"tasks/{task.task_id}.yaml"})


def build(run_dir: Path, task: Any) -> Path:
    """Write the run's project (`run_dir/proj`) from scratch; returns its root."""
    from mlops_factory.testing.kits.loops import PYPROJECT

    root = run_dir / PROJECT
    if root.exists():
        shutil.rmtree(root)
    for d in ("tasks", "tests", PLAN_DIR, "src"):
        (root / d).mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text(PYPROJECT, encoding="utf-8")
    for rel, src in layer_sources().items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, root / rel)
    for rel, text in sorted(task.files.items()):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    spec = task.spec()
    (root / PLAN_DIR / "m0.md").write_text(f"# M0\n\n## {spec.id}: {spec.title}\n", encoding="utf-8")
    (root / "tasks" / f"{spec.id}.yaml").write_text(
        yaml.safe_dump(dict(task.task), sort_keys=False), encoding="utf-8"
    )
    (root / ".gitignore").write_text(GITIGNORE, encoding="utf-8")
    _init_repository(root)
    return root


def fake_claude(run_dir: Path, task: Any) -> str:
    """The scripted fake CLI playing the task's steps (`loops.scripted_claude`; contacts no service)."""
    from mlops_factory.testing.kits.loops import fake_claude as make_fake

    return make_fake(run_dir, [s.script() for s in task.claude])


def claude_calls(shim: str) -> list[dict[str, Any]]:
    from mlops_factory.testing.kits.loops import calls

    return calls(shim)


def loop_config(version: Any, claude: str, model: str) -> Any:
    """The H04 `LoopConfig` of a harness version (completion is always the harness's)."""
    from mlops_factory.loops.checks import FastCheck
    from mlops_factory.loops.dev import LoopConfig

    return LoopConfig(
        claude=claude,
        actor="dev-loop",
        allowed_tools=tuple(version.allowed_tools),
        permission_mode=version.permission_mode,
        model=model,
        fast_checks=tuple(FastCheck(c.name, c.kind, tuple(c.args)) for c in version.fast_checks),
        poll_seconds=POLL_SECONDS,
        kill_grace_seconds=KILL_GRACE_SECONDS,
    )


def preset_resources(root: Path, task_id: str, limits: dict[str, float]) -> None:
    """Fix the run's dev-loop limits before the loop starts; the loop only ever lowers them."""
    from mlops_factory.control.budget import Budget
    from mlops_factory.control.ledger import Ledger
    from mlops_factory.paths import FactoryPaths

    paths = FactoryPaths(root)
    paths.factory.mkdir(parents=True, exist_ok=True)
    with Ledger(paths.control_db) as led:
        Budget(led).set_limits(f"dev_loop:{task_id}", limits, source="factory-loop resources")


__all__ = [
    "COPIES",
    "PROJECT",
    "build",
    "claude_calls",
    "contained",
    "fake_claude",
    "git_state",
    "head",
    "init_repository",
    "layer_sources",
    "loop_config",
    "preset_resources",
    "project_paths",
    "tampered",
    "walk_files",
]
