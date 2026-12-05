"""Protected versions a development loop pins when it starts (H04, X19).

The loop hashes these files when it is created and again before every step. Any difference stops
it in `waiting_human` (reason `protected_changed`): it never fixes, retries or completes on top of
changed hooks, prompts, evaluator, task definitions or harness code. A human resumes it after a
review, optionally re-pinning the new versions (`--rebaseline`).

Groups (first match wins, so every file belongs to one group):
- evaluator: the acceptance evaluator's members (G02 bundle: `evaluation/*.py`, the evaluation and
  predictor interfaces, `serving/loader.py`) of the project's `src/mlops_factory`, or of the
  running package when the project has none;
- acceptance: the files the task's scenario checks name (and the files under a directory check)
  plus every `conftest.py` on their paths (H04 review fix #1: Claude rewrote the acceptance tests
  and the loop completed). A change to a pinned one, or a new conftest.py, is a protected change.
  A check file that did not exist at creation may appear (the task writes its tests), but the
  loop then never completes on its own: new acceptance tests need a human review
  (`new_acceptance`);
- prompts: CLAUDE.md, AGENTS.md (Codex, OpenCode), subagent/command/skill definitions (`.agents/`
  included), prompt templates (the loop's own template included);
- hooks: everything else under `.claude/` (settings, local settings, loop settings, hook scripts),
  the other agents' settings and plugins (`.codex/`, `.opencode/`, `opencode.json`), the code the
  hooks run (hooks, parallel claims, path rules, operation policy), the agent-neutral guard and
  adapters (`src/mlops_factory/agents/`) and plugin code (`src/mlops_factory/plugins/`, `plugins/`);
- tasks: task definitions and committed evidence summaries;
- harness: the loop, harness and control code, shared interfaces and ports, contracts, test configuration,
  dependency lock and build files;
- git (H08): the repository's control files, read as files without running git (`git_control`):
  `.git` itself when it is a file or a link (a `gitdir:` pointer), and in the git directory (and the
  common directory of a linked work tree) `config`, `config.worktree`, `commondir`, `hooks/**`,
  `info/**` (exclude, attributes, sparse-checkout, grafts), `objects/info/alternates` and
  `http-alternates`, the same files of every submodule repository under `modules/` and the
  `config.worktree`/`commondir` of every linked work tree under `worktrees/`. Git runs code a
  configuration or hook names, and excludes hide files from the source snapshot, so a change to any
  of them stops the loop. Not pinned: the index, refs, logs and objects, which ordinary git use
  changes. A baseline taken before this group existed has no `git` entry; its digests are compared
  without it, and every pinned git file is then reported as changed (a human re-pins it).

Only paths and SHA-256 digests are recorded; file contents never leave the files.

`forbidden_files` lists bytecode, extension modules and path hooks anywhere in the tree (H04
review fix #2): `*.pyc`/`*.pyo`, anything under `__pycache__/`, `*.so`, `*.pyd`, `*.dylib`,
`*.pth`, `sitecustomize.py`, `usercustomize.py`. A `.so` or a crafted `.pyc` next to a `.py`
runs instead of the reviewed source on import, so the loop refuses any such file that is new or
changed since it started, even inside the allowed paths. A task whose
allowed paths may overlap a protected path cannot run in the loop (`protected_overlap`): the loop
could not tell its intended edits from tampering, so such tasks are developed with a human.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from mlops_factory.canonical import digest_bytes, digest_file, digest_json
from mlops_factory.pathrules import match_any
from mlops_factory.snapshot import AGENT_RUNTIME_GLOBS, AGENT_SECRET_GLOBS

EVALUATOR = "evaluator"
ACCEPTANCE = "acceptance"
GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "prompts",
        (
            "CLAUDE.md",
            "CLAUDE.local.md",
            # other coding agents' instructions (G06, ADR-0080): AGENTS.md is read by Codex and OpenCode,
            # `.agents/` holds Codex skills
            "AGENTS.md",
            "AGENTS.override.md",
            ".agents/**",
            ".claude/agents/**",
            ".claude/commands/**",
            ".claude/skills/**",
            "prompts/**",
            "src/mlops_factory/loops/prompts/**",
        ),
    ),
    (
        "hooks",
        (
            ".claude/**",
            # other coding agents' settings, hooks and plugins (G06): Codex, OpenCode
            ".codex/**",
            ".opencode/**",
            "opencode.json",
            "opencode.jsonc",
            # the agent-neutral guard, adapters and translators, and plugin code (G06, design 20 §3.1)
            "src/mlops_factory/agents/**",
            "src/mlops_factory/plugins/**",
            "plugins/**",
            # what the guard imports before it can decide (G07 review: a broken base model switched it off)
            "src/mlops_factory/__init__.py",
            "src/mlops_factory/contracts/__init__.py",
            "src/mlops_factory/contracts/base.py",
            "src/mlops_factory/_psutil_compat.py",
            "src/mlops_factory/harness/hooks.py",
            "src/mlops_factory/harness/parallel.py",
            "src/mlops_factory/pathrules.py",
            "src/mlops_factory/policy/**",
        ),
    ),
    ("tasks", ("tasks/**",)),
    (
        "harness",
        (
            "src/mlops_factory/loops/**",
            "src/mlops_factory/harness/**",
            "src/mlops_factory/layout.py",
            "src/mlops_factory/testing/kits/loops.py",
            "docs/dev/materials.yaml",
            "src/mlops_factory/control/**",
            "src/mlops_factory/interfaces/**",
            "src/mlops_factory/ports/**",
            "src/mlops_factory/obs/**",
            "src/mlops_factory/snapshot.py",
            "src/mlops_factory/canonical.py",
            "src/mlops_factory/paths.py",
            "contracts/**",
            "tests/conftest.py",
            "conftest.py",
            "pytest.ini",
            "tox.ini",
            "setup.cfg",
            "pyproject.toml",
            "uv.lock",
            "Makefile",
            ".python-version",
        ),
    ),
)
# A coding agent's login and session logs inside the project (`CODEX_HOME=.codex`) change on every call; they
# are not source (snapshot) and are never pinned. The project's agent settings next to them are (G06 review).
NOT_PINNED = (*AGENT_SECRET_GLOBS, *AGENT_RUNTIME_GLOBS)
GIT = "git"
GROUP_NAMES: tuple[str, ...] = (EVALUATOR, ACCEPTANCE, *(g for g, _ in GROUPS), GIT)
GIT_CONTROL_FILES = (
    "config",
    "config.worktree",
    "commondir",
    "objects/info/alternates",
    "objects/info/http-alternates",
)
GIT_CONTROL_DIRS = ("hooks", "info")
GIT_PATTERNS = (".git", ".git/**")
_SKIP_DIRS = frozenset({"__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache"})
FORBIDDEN_SUFFIXES = (".pyc", ".pyo", ".so", ".pyd", ".dylib", ".pth")
FORBIDDEN_NAMES = frozenset({"sitecustomize.py", "usercustomize.py"})
_SCAN_SKIP = frozenset(
    {".git", ".venv", ".factory", "node_modules", ".mypy_cache", ".ruff_cache", ".hypothesis"}
)
_SKIP_SUFFIXES = (".pyc", ".pyo")

Pinned = dict[str, dict[str, str]]  # {group: {path: digest}}


def _file_digest(path: Path) -> str:
    if path.is_symlink():  # never follow a link out of the project; its target is what is pinned
        return digest_bytes(b"symlink:" + os.readlink(path).encode())
    return digest_file(path)


def _expand(root: Path, pattern: str) -> list[str]:
    if pattern.endswith("/**"):
        base = root / pattern[:-3]
        if not base.is_dir() or base.is_symlink():
            return []
        out: list[str] = []
        for dirpath, dirs, files in os.walk(base):
            dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS)
            for name in sorted(files):
                if name.endswith(_SKIP_SUFFIXES) or name == ".DS_Store":
                    continue
                out.append(Path(dirpath, name).relative_to(root).as_posix())
        return out
    p = root / pattern
    return [pattern] if p.is_file() or p.is_symlink() else []


def evaluator_base(root: Path) -> Path:
    """The evaluator source that matters for this project: its own package copy, else the running one."""
    own = root / "src" / "mlops_factory"
    if (own / "evaluation").is_dir():
        return own
    from mlops_factory.evaluation.bundle import package_root

    return package_root()


def _evaluator(root: Path) -> dict[str, str]:
    from mlops_factory.evaluation.bundle import EvaluatorBundleError, evaluator_files, loading_files

    base = evaluator_base(root).resolve()
    try:
        # V11: the evaluator bundle v2 no longer holds the candidate loading path; the loop still protects it
        files = evaluator_files(base) | loading_files(base)
    except EvaluatorBundleError as exc:
        # an incomplete evaluator is pinned as such: becoming complete (or vice versa) is a change
        return {"<evaluator>": digest_bytes(str(exc).encode())}
    out: dict[str, str] = {}
    root_r = root.resolve()
    for member, path in files.items():
        p = path.resolve() if not path.is_symlink() else path
        try:
            key = p.relative_to(root_r).as_posix()
        except ValueError:
            key = f"<package>/{member}"
        out[key] = _file_digest(path)
    return out


@dataclass(frozen=True)
class Acceptance:
    """What the task's scenario checks name: files, directories, and the conftest.py on their paths."""

    files: tuple[str, ...] = ()
    dirs: tuple[str, ...] = ()
    conftests: tuple[str, ...] = ()

    def may_appear(self, rel: str) -> bool:
        """A new file that may be created by the task (a test file it names), never a conftest."""
        if PurePosixPath(rel).name == "conftest.py":
            return False
        return rel in self.files or any(rel.startswith(d + "/") for d in self.dirs)

    def as_dict(self) -> dict[str, list[str]]:
        return {"files": list(self.files), "dirs": list(self.dirs), "conftests": list(self.conftests)}


def acceptance_of(checks: Iterable[str]) -> Acceptance:
    files: set[str] = set()
    dirs: set[str] = set()
    for c in checks:
        if c.endswith("/"):
            dirs.add(c.rstrip("/"))
            continue
        files.add(c.split("::", 1)[0].split("[", 1)[0])
    conftests: set[str] = set()
    for p in files | dirs:
        parts = PurePosixPath(p).parts
        upto = len(parts) if p in dirs else len(parts) - 1
        for i in range(upto + 1):
            conftests.add("/".join((*parts[:i], "conftest.py")))
    return Acceptance(tuple(sorted(files)), tuple(sorted(dirs)), tuple(sorted(conftests)))


def _acceptance(root: Path, acc: Acceptance) -> dict[str, str]:
    rels = set(acc.files) | set(acc.conftests)
    for d in acc.dirs:
        rels |= {r for r in _expand(root, d + "/**") if r.endswith(".py")}
    return {
        r: _file_digest(root / r) for r in sorted(rels) if (root / r).is_file() or (root / r).is_symlink()
    }


def capture(root: Path, acceptance: Acceptance | None = None) -> Pinned:
    """{group: {path: digest}} of every protected file that exists now."""
    pinned: Pinned = {EVALUATOR: _evaluator(root)}
    pinned[ACCEPTANCE] = _acceptance(root, acceptance) if acceptance else {}
    seen = set(pinned[EVALUATOR]) | set(pinned[ACCEPTANCE])
    for group, patterns in GROUPS:
        files: dict[str, str] = {}
        for pattern in patterns:
            for rel in _expand(root, pattern):
                if rel in seen or match_any(rel, NOT_PINNED):
                    continue
                seen.add(rel)
                files[rel] = _file_digest(root / rel)
        pinned[group] = dict(sorted(files.items()))
    pinned[GIT] = git_control(root)
    return pinned


def group_digests(pinned: Pinned) -> dict[str, str]:
    """{group: digest}; the `git` group only when pinned (a baseline from before H08 has none)."""
    return {g: digest_json(pinned.get(g, {})) for g in GROUP_NAMES if g != GIT or GIT in pinned}


def _pointer(path: Path, base: Path | None = None) -> Path | None:
    """The directory a `gitdir: <path>` file (or a `commondir` file) names, relative to `base` (the
    directory of the name git read it under; default: the file's own directory); None when it does
    not name one."""
    try:
        text = path.read_text(encoding="utf-8", errors="surrogateescape").strip()
    except OSError:
        return None
    text = text.removeprefix("gitdir:").strip()
    if not text:
        return None
    target = Path(text) if os.path.isabs(text) else (base or path.parent) / text
    return target if target.is_dir() else None


def _control_entry(path: Path) -> str | None:
    if path.is_symlink():  # never followed: where it points is what is pinned
        return "symlink:" + os.readlink(path)
    if path.is_file():
        return digest_file(path)
    return None


def _git_dir_control(gitdir: Path, prefix: str, out: dict[str, str], depth: int = 0) -> None:
    for rel in GIT_CONTROL_FILES:
        entry = _control_entry(gitdir / rel)
        if entry is not None:
            out[f"{prefix}/{rel}"] = entry
    for rel in GIT_CONTROL_DIRS:
        base = gitdir / rel
        if base.is_symlink():
            out[f"{prefix}/{rel}"] = "symlink:" + os.readlink(base)
            continue
        if not base.is_dir():
            continue
        for dirpath, dirs, files in os.walk(base):
            for d in [d for d in dirs if os.path.islink(os.path.join(dirpath, d))]:
                out[f"{prefix}/{Path(dirpath, d).relative_to(gitdir).as_posix()}"] = "symlink:" + os.readlink(
                    os.path.join(dirpath, d)
                )
            dirs[:] = sorted(d for d in dirs if not os.path.islink(os.path.join(dirpath, d)))
            for name in sorted(files):
                f = Path(dirpath, name)
                entry = _control_entry(f)
                if entry is not None:
                    out[f"{prefix}/{f.relative_to(gitdir).as_posix()}"] = entry
    if depth >= 4:  # submodules of submodules: deep enough for any real layout
        return
    modules = gitdir / "modules"
    if modules.is_dir() and not modules.is_symlink():
        for dirpath, dirs, _files in os.walk(modules):
            here = Path(dirpath)
            if here != modules and (here / "HEAD").exists():  # a submodule's git directory
                _git_dir_control(here, f"{prefix}/{here.relative_to(gitdir).as_posix()}", out, depth + 1)
                dirs[:] = []
                continue
            dirs[:] = sorted(d for d in dirs if not os.path.islink(os.path.join(dirpath, d)))
    worktrees = gitdir / "worktrees"
    if worktrees.is_dir() and not worktrees.is_symlink():
        for wt in sorted(worktrees.iterdir()):
            for rel in ("config.worktree", "commondir"):
                entry = _control_entry(wt / rel)
                if entry is not None:
                    out[f"{prefix}/worktrees/{wt.name}/{rel}"] = entry


def git_control(root: Path) -> dict[str, str]:
    """{path: digest} of the repository's control files (the `git` group), by reading files only.

    `.git` as a directory: its control files under `.git/`. `.git` as a file (`gitdir:` pointer of a
    linked work tree or submodule) or a link: the pointer itself as `.git` (a link's target, and the
    content of a pointer file it leads to, as `.git/@pointer`), the control files of the directory it
    names under `.git/`, and those of that directory's common directory (`commondir`) under
    `.git/@common/`. A link is followed for reading only; nothing is written and git never runs."""
    dot = root / ".git"
    out: dict[str, str] = {}
    gitdir: Path | None = None
    if dot.is_symlink():
        out[".git"] = "symlink:" + os.readlink(dot)
        target = dot.resolve()
        if target.is_dir():
            gitdir = target
        elif target.is_file():
            out[".git/@pointer"] = digest_file(target)
            gitdir = _pointer(target, root)
    elif dot.is_file():
        out[".git"] = digest_file(dot)
        gitdir = _pointer(dot)
    elif dot.is_dir():
        gitdir = dot
    if gitdir is None:
        return dict(sorted(out.items()))
    _git_dir_control(gitdir, ".git", out)
    common = _pointer(gitdir / "commondir") if (gitdir / "commondir").is_file() else None
    if common is not None and common.resolve() != gitdir.resolve():
        _git_dir_control(common, ".git/@common", out)
    return dict(sorted(out.items()))


def changed(baseline: Pinned, current: Pinned, acceptance: Acceptance | None = None) -> dict[str, list[str]]:
    """{group: sorted changed/added/removed paths} for every group that differs.

    A check file the task may create (`Acceptance.may_appear`) that was absent at the baseline is
    not a change here; `new_acceptance` reports it so completion waits for a human."""
    out: dict[str, list[str]] = {}
    for g in GROUP_NAMES:
        a, b = baseline.get(g, {}), current.get(g, {})
        diff = sorted(p for p in a.keys() | b.keys() if a.get(p) != b.get(p))
        if g == ACCEPTANCE and acceptance is not None:
            diff = [p for p in diff if not (p not in a and p in b and acceptance.may_appear(p))]
        if diff:
            out[g] = diff
    return out


def new_acceptance(baseline: Pinned, current: Pinned, acceptance: Acceptance) -> list[str]:
    """Acceptance test files that exist now but were not pinned (need a human review)."""
    a, b = baseline.get(ACCEPTANCE, {}), current.get(ACCEPTANCE, {})
    return sorted(p for p in b if p not in a and acceptance.may_appear(p))


def forbidden_files(root: Path) -> dict[str, str]:
    """{path: digest} of bytecode, extension-module and path-hook files anywhere in the project."""
    out: dict[str, str] = {}
    for dirpath, dirs, files in os.walk(root):
        dirs[:] = sorted(
            d for d in dirs if d not in _SCAN_SKIP and not os.path.islink(os.path.join(dirpath, d))
        )
        rel_dir = Path(dirpath).relative_to(root)
        cache = "__pycache__" in rel_dir.parts
        for name in sorted(files):
            if cache or name.endswith(FORBIDDEN_SUFFIXES) or name in FORBIDDEN_NAMES:
                rel = (rel_dir / name).as_posix()
                out[rel] = _file_digest(root / rel)
    return out


def forbidden_changes(baseline: dict[str, str], current: dict[str, str]) -> list[str]:
    """Forbidden files that are new or changed since the baseline (removals are fine)."""
    return sorted(p for p, d in current.items() if baseline.get(p) != d)


def patterns(root: Path) -> list[str]:
    """Every protected path pattern (for the allowed-path overlap check; acceptance files excluded:
    a task normally owns its own test files)."""
    out = [p for _, pats in GROUPS for p in pats]
    out += list(GIT_PATTERNS)
    out += [p for p in _evaluator(root) if not p.startswith("<")]
    return out


def protected_overlap(root: Path, allowed_paths: list[str]) -> list[tuple[str, str]]:
    """(allowed, protected) pairs that may address the same file (conservative, ADR-0014 rule)."""
    from mlops_factory.harness.parallel import may_overlap

    prot = patterns(root)
    return [(a, p) for a in allowed_paths for p in prot if may_overlap(a, p)]
