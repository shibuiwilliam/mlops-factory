"""A throwaway work tree for one agent call, and the controlled import of its changes (G10, design 20 §3.5).

`create` copies the project's source files (what the source snapshot lists: no `.factory`, no data, no
secrets, no caches) into a new directory outside the project and records their digests. The agent works there.
`changes` lists what differs afterwards. `import_changes` applies them to the project only when EVERY change
is acceptable, and otherwise applies nothing and names each refused path with its reason:

- `outside_allowed`: not inside the task's allowed paths;
- `protected`: a protected path (the dev loop's pins: hooks, prompts, tasks, harness, contracts,
  evaluator ...);
- `forbidden_file`: bytecode, an extension module or a path hook (`*.pyc`, `*.so`, `*.pth`,
  `sitecustomize.py`);
- `not_source`: a path the snapshot excludes (secrets, data, runtime state, caches);
- `symlink` / `not_a_file`: a link or anything but a regular file;
- `unsafe_path`: absolute, `..`, or not representable.

This is the controller's check, not the agent's: it holds whatever the agent did inside the tree, but only for
the files the import applies. What the agent could read or send while it ran is the OS boundary's concern
(`isolation/agent_boundary.py`).
"""

from __future__ import annotations

import os
import shutil
import stat
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Literal

from mlops_factory.canonical import digest_file
from mlops_factory.pathrules import match_any, normalize_rel
from mlops_factory.snapshot import exclusion_reason, take_snapshot

ChangeKind = Literal["added", "modified", "deleted"]
RefusalReason = Literal[
    "outside_allowed", "protected", "forbidden_file", "not_source", "symlink", "not_a_file", "unsafe_path"
]
# Directories the tree never compares: the agent's caches and the links the controller placed there
IGNORED_DIRS = frozenset(
    {".venv", "__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache", ".hypothesis"}
)


@dataclass(frozen=True)
class Change:
    path: str
    kind: ChangeKind


@dataclass
class Worktree:
    path: Path
    baseline: dict[str, str]  # rel -> digest of the copied source files


@dataclass
class ImportResult:
    applied: list[Change] = field(default_factory=list)
    refused: list[tuple[str, RefusalReason]] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.refused


def create(root: Path, dest: Path) -> Worktree:
    """Copy the project's source files into `dest` (a new directory outside the project)."""
    root = root.resolve()
    dest = dest.resolve()
    if dest == root or root in dest.parents:
        raise ValueError("the work tree must be outside the project")
    dest.mkdir(parents=True, exist_ok=False)
    baseline: dict[str, str] = {}
    for entry in take_snapshot(root).files:
        rel = str(entry["path"])
        src = root / rel
        out = dest / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        if entry.get("symlink_target") is not None:
            os.symlink(os.readlink(src), out)  # a link stays a link (it is not followed)
            baseline[rel] = "symlink:" + os.readlink(src)
            continue
        shutil.copy2(src, out)
        baseline[rel] = digest_file(out)
    return Worktree(dest, baseline)


def _walk(base: Path) -> list[str]:
    out: list[str] = []
    for dirpath, dirs, files in os.walk(base, followlinks=False):
        rel_dir = Path(dirpath).relative_to(base)
        keep = []
        for d in dirs:
            p = Path(dirpath) / d
            if d in IGNORED_DIRS:
                continue
            if p.is_symlink():  # a link to a directory is listed (and refused), never followed
                out.append((rel_dir / d).as_posix())
                continue
            keep.append(d)
        dirs[:] = sorted(keep)
        # a dangling `.venv` link is listed as a file by os.walk: the ignored names never count
        out += [(rel_dir / f).as_posix() for f in sorted(files) if f not in IGNORED_DIRS]
    return out


def changes(wt: Worktree) -> list[Change]:
    """What differs from the copy: added, modified (content or kind) and deleted paths."""
    now = _walk(wt.path)
    out: list[Change] = []
    for rel in now:
        p = wt.path / rel
        if rel not in wt.baseline:
            out.append(Change(rel, "added"))
            continue
        before = wt.baseline[rel]
        if p.is_symlink():
            cur = "symlink:" + os.readlink(p)
        elif p.is_file():
            cur = digest_file(p)
        else:
            cur = "other"
        if cur != before:
            out.append(Change(rel, "modified"))
    present = set(now)
    out += [Change(rel, "deleted") for rel in sorted(wt.baseline) if rel not in present]
    return sorted(out, key=lambda c: c.path)


def _refusal(root: Path, wt: Worktree, ch: Change, allowed: list[str]) -> RefusalReason | None:
    from mlops_factory.loops import protected

    rel = normalize_rel(ch.path)
    if rel is None or rel != ch.path or rel.startswith("/"):
        return "unsafe_path"
    if not allowed or not match_any(rel, allowed):
        return "outside_allowed"
    if match_any(rel, tuple(protected.patterns(root))):
        return "protected"
    name = PurePosixPath(rel).name
    if (
        rel.endswith(protected.FORBIDDEN_SUFFIXES)
        or name in protected.FORBIDDEN_NAMES
        or "__pycache__" in PurePosixPath(rel).parts
    ):
        return "forbidden_file"
    if exclusion_reason(rel) is not None:
        return "not_source"
    if ch.kind == "deleted":
        return None
    p = wt.path / rel
    if p.is_symlink():
        return "symlink"
    try:
        mode = p.lstat().st_mode
    except OSError:
        return "not_a_file"
    if not stat.S_ISREG(mode):
        return "not_a_file"
    return None


def import_changes(root: Path, wt: Worktree, allowed_paths: list[str]) -> ImportResult:
    """Apply the tree's changes to the project only if every one is acceptable (else apply none)."""
    found = changes(wt)
    result = ImportResult()
    for ch in found:
        why = _refusal(root, wt, ch, allowed_paths)
        if why is not None:
            result.refused.append((ch.path, why))
    if result.refused:
        return result
    for ch in found:
        target = root / ch.path
        if ch.kind == "deleted":
            if target.is_file() or target.is_symlink():
                target.unlink()
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_name(target.name + ".factory-import")
            shutil.copyfile(wt.path / ch.path, tmp)
            os.replace(tmp, target)
        result.applied.append(ch)
    return result


def remove(wt: Worktree) -> None:
    shutil.rmtree(wt.path, ignore_errors=True)
