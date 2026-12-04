"""Source snapshot: enumerate project files and compute a SHA-256 digest.

Included: tracked files plus untracked files that are not git-ignored, when the project root is the
top of its own git work tree; otherwise every file under the root (a directory walk: the root is not
a git work tree, or it lies inside another checkout, possibly in a directory that checkout ignores,
where git would answer for the outer repository and could list nothing).
Excluded files are never dropped silently: each appears in `excluded` with a
reason (secret, data, cache, editor-local, node-modules, build-output, too-large). `excluded_counts` is a
helper (used by tests and reports) that totals the entries per reason; it is not part of `as_dict()` and no
command prints it. Stdlib-only.
See docs/dev/adr/0001-project-boundary-and-storage.md.

Git is run hardened (H08, docs/dev/adr/0060-harness-hardening.md). A work tree's configuration is data
that anyone who can write the work tree controls, and git runs commands it names (an fsmonitor hook,
hooks, filter drivers, ...) in the process that calls git, outside any sandbox of the writer. So:
- every call passes `GIT_CONFIG_OVERRIDES` (command-line settings win over every configuration file)
  and runs in `git_env()`: no system or global configuration, no optional locks (the index is never
  written, so no index hook fires), no GIT_* variable of the caller (GIT_DIR, GIT_WORK_TREE,
  GIT_CONFIG_* ...);
- before git reads the index, the repository's configuration is listed (`git config --list`, which
  only parses files) and a work tree that sets a key of `UNSAFE_CONFIG` is refused
  (`SnapshotRefused`), never inspected;
- only `rev-parse`, `config --list`, `ls-files` and `ls-tree` run: none of them converts file
  contents, so no filter driver can run even if the configuration changed after the check.
  `git_dirty` is therefore computed here from the files and the index/HEAD listings (git blob ids)
  instead of `git status`.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import stat
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mlops_factory.canonical import digest_bytes, digest_file, digest_json
from mlops_factory.layout import BOOKKEEPING
from mlops_factory.pathrules import SECRET_GLOBS, match_any

SCHEMA_VERSION = "factory.source-snapshot/v1"
MAX_SOURCE_FILE_BYTES = 5 * 1024 * 1024
GIT_TIMEOUT_SECONDS = 60

GIT_CONFIG_OVERRIDES: tuple[str, ...] = (
    "core.fsmonitor=false",
    "core.hooksPath=/dev/null",
    "core.untrackedCache=false",
)
"""`-c` settings of every snapshot git call: a repository's fsmonitor hook and hooks directory are
never used, and the untracked cache is neither read nor written."""
GIT_ENV: dict[str, str] = {
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_CONFIG_GLOBAL": "/dev/null",
    "GIT_OPTIONAL_LOCKS": "0",
    "GIT_NO_REPLACE_OBJECTS": "1",
}
"""Set on every snapshot git call (after removing the caller's GIT_* variables)."""

UNSAFE_CONFIG: tuple[tuple[str, frozenset[str] | None], ...] = (
    ("include", None),
    ("includeif", None),
    ("filter", None),
    (
        "core",
        frozenset(
            {
                "fsmonitor",
                "hookspath",
                "sshcommand",
                "pager",
                "editor",
                "askpass",
                "gitproxy",
                "alternaterefscommand",
                "worktree",
            }
        ),
    ),
    ("diff", frozenset({"external", "command", "textconv"})),
    ("merge", frozenset({"driver"})),
    ("difftool", None),
    ("mergetool", None),
    ("credential", frozenset({"helper"})),
    ("gpg", frozenset({"program", "defaultkeycommand"})),
    ("sequence", frozenset({"editor"})),
    ("pager", None),
    ("uploadpack", frozenset({"packobjectshook"})),
    ("remote", frozenset({"uploadpack", "receivepack", "vcs"})),
    ("submodule", frozenset({"update"})),
    ("browser", None),
    ("man", None),
    ("web", None),
    ("instaweb", None),
    ("guitool", None),
    ("sendemail", None),
    ("trace2", None),
)
"""Repository configuration a snapshot refuses: (section, variable names; None: any variable). These
keys name commands git (or a git tool) runs, read further configuration files (include), redirect
the work tree, or write files (trace2). Aliases are not listed: git never lets an alias replace the
built-in commands the snapshot runs."""

WALK_SKIP = frozenset({".git", ".venv", ".factory"})
COLLAPSED_DIR_NAMES = frozenset({"node_modules"})
COLLAPSED_DIRS = frozenset({"console/dist", "console/test-results", "console/playwright-report"})
"""Directories the directory walk (no git) does not enter: each is recorded as one excluded entry
(`<dir>/`, reason from `EXCLUSION_RULES`) instead of one entry per file (a node_modules holds tens of
thousands). The same directories are excluded file by file when git lists them."""

# (reason, patterns). Order matters: first match wins. Matching is case-folded
# (pathrules); the secret list is shared with the policy and the hooks.
# A coding agent's home inside the project (CODEX_HOME=.codex, G06): its login and its session logs are
# never source. The project's own `.codex/config.toml`, hooks and rules are, and stay in the snapshot.
AGENT_SECRET_GLOBS = ("**/.codex/auth.json", "**/.opencode/auth.json")
AGENT_RUNTIME_GLOBS = (
    "**/.codex/sessions/**",
    "**/.codex/archived_sessions/**",
    "**/.codex/log/**",
    "**/.codex/history.jsonl",
)
EXCLUSION_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("secret", (*SECRET_GLOBS, *AGENT_SECRET_GLOBS)),
    ("runtime-state", (".factory/**", "mlruns/**", ".dvc/cache/**", ".dvc/tmp/**", *AGENT_RUNTIME_GLOBS)),
    # the console's installed packages and generated output (M7, ADR-0071). The source (`console/src`,
    # `console/e2e`, `package.json`, `package-lock.json`) is not matched and stays in the snapshot.
    ("node-modules", ("**/node_modules/**",)),
    (
        "build-output",
        (
            "console/dist/**",
            "console/test-results/**",
            "console/playwright-report/**",
            "console/coverage/**",
            "console/*.tsbuildinfo",
        ),
    ),
    (
        "cache",
        (
            "**/__pycache__/**",
            ".pytest_cache/**",
            ".mypy_cache/**",
            ".ruff_cache/**",
            ".hypothesis/**",
            ".venv/**",
        ),
    ),
    ("editor-local", (".vscode/**", ".idea/**", "**/.DS_Store", ".claude/settings.local.json")),
    (
        "data",
        (
            "**/*.csv",
            "**/*.parquet",
            "**/*.xlsx",
            "**/*.zip",
            "**/*.gz",
            "**/*.npy",
            "**/*.npz",
            "**/*.safetensors",
            "**/*.pt",
            "**/*.pth",
            "**/*.pkl",
            "**/*.joblib",
            "**/*.skops",
            "**/*.sqlite",
            "**/*.db",
        ),
    ),
]
# Small committed fixtures are source even if they look like data.
DATA_ALLOW_PREFIXES = ("fixtures/",)


CODE_SCHEMA_VERSION = "factory.source-code-snapshot/v1"


class SnapshotRefused(RuntimeError):
    """The work tree is not inspected: its git configuration could make git run a command (or git
    did not answer in time). `reasons` are configuration key shapes (`core.fsmonitor`,
    `filter.*.clean`), never values or subsection names."""

    def __init__(self, reasons: list[str]) -> None:
        self.reasons = tuple(reasons)
        super().__init__("snapshot refused (unsafe git work tree): " + ", ".join(self.reasons))


def exclusion_reason(rel: str) -> str | None:
    for reason, patterns in EXCLUSION_RULES:
        if reason == "data" and rel.startswith(DATA_ALLOW_PREFIXES):
            continue
        if match_any(rel, patterns):
            return reason
    return None


@dataclass
class Snapshot:
    root: Path
    git_head: str | None
    git_dirty: bool | None
    files: list[dict[str, Any]] = field(default_factory=list)
    excluded: list[dict[str, str]] = field(default_factory=list)

    @property
    def digest(self) -> str:
        return digest_json({"schema_version": SCHEMA_VERSION, "files": self.files})

    @property
    def excluded_counts(self) -> dict[str, int]:
        """How many excluded entries each reason holds. An entry is a file, or a whole directory for the
        collapsed ones (`git-ignored`, `nested-repo`, and a `node_modules` or console build directory
        found by the directory walk). A helper for tests and reports: not part of `as_dict()` (that
        document is embedded in candidates, whose shape is fixed, contracts v1) and not printed by any
        command."""
        counts: dict[str, int] = {}
        for entry in self.excluded:
            counts[entry["reason"]] = counts.get(entry["reason"], 0) + 1
        return dict(sorted(counts.items()))

    @property
    def code_digest(self) -> str:
        """Digest without the bookkeeping files that `task done` and the reports rewrite (ADR-0064).

        The strict `digest` decides whether a task may be completed. This one tells a later reader
        whether the *code* is the one that was verified, even after other tasks were completed."""
        files = [f for f in self.files if not match_any(str(f["path"]), BOOKKEEPING)]
        return digest_json({"schema_version": CODE_SCHEMA_VERSION, "files": files})

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "digest": self.digest,
            "git_head": self.git_head,
            "git_dirty": self.git_dirty,
            "file_count": len(self.files),
            "files": self.files,
            "excluded": self.excluded,
        }


# ----------------------------------------------------------------------------- hardened git


def git_env() -> dict[str, str]:
    """The environment of a snapshot git call: the caller's without any GIT_* variable, plus GIT_ENV."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_ENV)
    return env


def git_argv(git: str, root: Path, *args: str) -> list[str]:
    """`git --no-pager -c <override> ... -C <root> <args>`."""
    argv = [git, "--no-pager"]
    for setting in GIT_CONFIG_OVERRIDES:
        argv += ["-c", setting]
    return [*argv, "-C", str(root), *args]


def _git_out(root: Path, *args: str) -> bytes | None:
    git = shutil.which("git")
    if git is None:
        return None
    try:
        proc = subprocess.run(
            git_argv(git, root, *args),
            env=git_env(),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=GIT_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired as exc:  # e.g. a FIFO named as an ignore file
        raise SnapshotRefused([f"git_timeout:{args[0]}"]) from exc
    return proc.stdout if proc.returncode == 0 else None


def git_lines(root: Path, *args: str) -> list[str] | None:
    """NUL-separated output of a hardened git call in `root` (None: git failed or is missing)."""
    out = _git_out(root, *args)
    if out is None:
        return None
    return [p for p in out.decode("utf-8", "surrogateescape").split("\0") if p]


def _unsafe_key(key: str) -> str | None:
    section, _, rest = key.partition(".")
    section = section.lower()
    name = rest.rsplit(".", 1)[-1].lower()
    for sec, names in UNSAFE_CONFIG:
        if section == sec and (names is None or name in names):
            return f"{sec}.*.{name}" if "." in rest else f"{sec}.{name}"
    return None


def _config(root: Path) -> list[tuple[str, str, str | None]] | None:
    """(scope, key, value) of every setting git would use in `root` (includes followed, values
    untrusted and never output); None if git cannot list it."""
    out = _git_out(root, "config", "--list", "--show-scope", "-z")
    if out is None:
        return None
    parts = out.decode("utf-8", "surrogateescape").split("\0")
    entries: list[tuple[str, str, str | None]] = []
    for scope, item in zip(parts[0::2], parts[1::2], strict=False):
        key, sep, value = item.partition("\n")
        entries.append((scope, key, value if sep else None))
    return entries


def _unsafe(entries: list[tuple[str, str, str | None]] | None) -> list[str]:
    if entries is None:
        return ["config:unreadable"]
    found = {r for scope, key, _ in entries if scope != "command" and (r := _unsafe_key(key))}
    return sorted(found)


def unsafe_git_config(root: Path) -> list[str]:
    """The key shapes of the repository's configuration that a snapshot refuses (`UNSAFE_CONFIG`);
    `config:unreadable` when git cannot list it. Only repository settings count: the snapshot's own
    command-line overrides are skipped, and system/global files are not read (`git_env`)."""
    return _unsafe(_config(root))


def _same_dir(a: str, b: Path) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


def git_toplevel(root: Path) -> str | None:
    """Where git's discovery from `root` lands (hardened call; None: not in a work tree)."""
    out = _git_out(root, "rev-parse", "--show-toplevel")
    if out is None:
        return None
    text = out.decode("utf-8", "surrogateescape")
    return text[:-1] if text.endswith("\n") else text


# ----------------------------------------------------------------------------- dirty (no git status)


def _blob_id(path: Path, algo: str, st: os.stat_result) -> str:
    h = hashlib.new(algo)
    if stat.S_ISLNK(st.st_mode):
        data = os.fsencode(os.readlink(path))
        h.update(b"blob %d\0" % len(data))
        h.update(data)
        return h.hexdigest()
    h.update(b"blob %d\0" % st.st_size)
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _worktree_differs(path: Path, mode: str, oid: str, algo: str, filemode: bool) -> bool:
    try:
        st = path.lstat()
    except OSError:
        return True  # deleted
    if stat.S_ISLNK(st.st_mode):
        have = "120000"
    elif stat.S_ISREG(st.st_mode):
        have = "100755" if st.st_mode & stat.S_IXUSR else "100644"
        if not filemode and mode in ("100644", "100755"):
            have = mode
    else:
        return True  # a directory (or something else) where the index has a file
    return have != mode or _blob_id(path, algo, st) != oid


def _bool(value: str | None) -> bool:
    return value is None or value.strip().lower() not in ("false", "no", "off", "0", "")


def _dirty(
    root: Path, candidates: set[str], head: str | None, config: list[tuple[str, str, str | None]]
) -> bool | None:
    """Whether the work tree differs from HEAD (staged, unstaged or untracked, not ignored), from the
    index and HEAD listings and the files themselves. Like `git status --ignore-submodules=dirty`,
    except that no content conversion is applied (eol, ident, filters): a repository that converts
    content can be reported dirty where `git status` says clean. Skip-worktree and assume-unchanged
    entries are not compared with the files (as git does). None: git did not answer."""
    fmt = _git_out(root, "rev-parse", "--show-object-format")
    index = git_lines(root, "ls-files", "-z", "--stage", "-v")
    if fmt is None or index is None:
        return None
    algo = fmt.decode().strip()
    if algo not in ("sha1", "sha256"):
        return None
    filemode = True
    for scope, key, value in config:
        if scope != "command" and key.lower() == "core.filemode":
            filemode = _bool(value)
    entries: dict[str, tuple[str, str, str]] = {}
    for line in index:
        meta, _, path = line.partition("\t")
        tag, mode, oid, stage = meta.split(" ")
        if stage != "0":
            return True  # unmerged
        entries[path] = (tag, mode, oid)
    if candidates - entries.keys():
        return True  # untracked and not ignored
    tree: dict[str, tuple[str, str]] = {}
    if head is not None:
        listed = git_lines(root, "ls-tree", "-r", "-z", "--full-tree", head)
        if listed is None:
            return None
        for line in listed:
            meta, _, path = line.partition("\t")
            mode, _kind, oid = meta.split(" ")
            tree[path] = (mode, oid)
    if {p: (m, o) for p, (_t, m, o) in entries.items()} != tree:
        return True  # staged changes
    for path, (tag, mode, oid) in entries.items():
        if tag == "S" or tag.islower() or mode == "160000":
            continue  # skip-worktree / assume-unchanged; a submodule's checkout is not inspected
        if _worktree_differs(root / path, mode, oid, algo, filemode):
            return True
    return False


# ----------------------------------------------------------------------------- enumeration


def walk_files(root: Path) -> list[str]:
    """Every file under `root` except `WALK_SKIP` directories; a link to a directory is listed as a
    file (its target is what the snapshot records), not followed and not dropped. A directory of
    `COLLAPSED_DIR_NAMES`/`COLLAPSED_DIRS` is listed once, as `<dir>/`, without its files."""
    out: list[str] = []
    for dirpath, dirs, files in os.walk(root):
        keep = []
        for d in dirs:
            if d in WALK_SKIP:
                continue
            rel_dir = Path(dirpath, d).relative_to(root).as_posix()
            if os.path.islink(os.path.join(dirpath, d)):
                out.append(rel_dir)
                continue
            if d in COLLAPSED_DIR_NAMES or rel_dir in COLLAPSED_DIRS:
                out.append(rel_dir + "/")  # one entry; take_snapshot records it with its reason
                continue
            keep.append(d)
        dirs[:] = keep
        for name in files:
            out.append(Path(dirpath, name).relative_to(root).as_posix())
    return sorted(out)


def _candidate_files(root: Path) -> tuple[list[str], str | None, bool | None, bool]:
    """(paths, git head, git dirty, listed by git). Git lists only when `root` is the top of its own
    work tree and that work tree's configuration is safe (else `SnapshotRefused`)."""
    top = git_toplevel(root)
    if top is None or not _same_dir(top, root):  # no work tree, or another checkout's: walk
        return walk_files(root), None, None, False
    config = _config(root)  # before anything reads the index
    unsafe = _unsafe(config)
    if unsafe or config is None:
        raise SnapshotRefused(unsafe)
    listed = git_lines(root, "ls-files", "-z", "--cached", "--others", "--exclude-standard")
    if listed is None:
        return walk_files(root), None, None, False
    head = git_lines(root, "rev-parse", "HEAD")
    # rev-parse output is newline-terminated, not NUL separated
    head_sha = head[0].strip() if head else None
    rels = set(listed)
    return sorted(rels), head_sha, _dirty(root, rels, head_sha, config), True


def take_snapshot(root: Path) -> Snapshot:
    rels, head, dirty, by_git = _candidate_files(root)
    snap = Snapshot(root=root, git_head=head, git_dirty=dirty)
    for rel in rels:
        if rel.endswith("/"):
            # git lists an untracked nested repository as a directory; the walk lists a collapsed
            # node_modules or console build directory the same way. The reason is the one the
            # directory's files would get.
            dir_reason = exclusion_reason(rel + "x")
            snap.excluded.append(
                {
                    "path": rel,
                    "reason": dir_reason if dir_reason in ("node-modules", "build-output") else "nested-repo",
                }
            )
            continue
        path = root / rel
        reason = exclusion_reason(rel)
        if reason is None and path.is_symlink():
            # the link itself is source: its target is part of the digest
            target = os.readlink(path)
            snap.files.append(
                {
                    "path": rel,
                    "sha256": digest_bytes(target.encode()),
                    "mode": "120000",
                    "symlink_target": target,
                }
            )
            continue
        if reason is None and not path.is_file():
            continue  # deleted but still in index
        if reason is None and path.stat().st_size > MAX_SOURCE_FILE_BYTES:
            reason = "too-large"
        if reason is not None:
            snap.excluded.append({"path": rel, "reason": reason})
            continue
        mode = "755" if os.access(path, os.X_OK) else "644"
        snap.files.append({"path": rel, "sha256": digest_file(path), "mode": mode})
    if by_git:
        ignored = git_lines(
            root, "ls-files", "-z", "--others", "--ignored", "--exclude-standard", "--directory"
        )
        for rel in ignored or []:
            snap.excluded.append({"path": rel, "reason": "git-ignored"})
    return snap


def file_digests(root: Path, rels: list[str]) -> dict[str, str]:
    """Digest of specific project files (e.g. uv.lock, dvc.lock)."""
    return {rel: digest_file(root / rel) for rel in rels if (root / rel).is_file()}
