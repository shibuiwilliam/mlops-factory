"""One set of path-matching rules shared by the policy, the hooks and the snapshot.

Review fix (ADR-0005/0006 amendment): matching used to differ between modules
and was case-sensitive although the default macOS filesystem is not, so
`.FACTORY/...` or `.ENV` slipped past checks written for `.factory/...`/`.env`.

Semantics (case-folded on both sides):
- `**/x`   matches `x` at any depth, including the top level;
- `x/**`   matches `x` itself and everything below it;
- otherwise fnmatch on the full project-relative POSIX path.
Stdlib-only.
"""

from __future__ import annotations

import functools
import os
import re
from collections.abc import Iterable
from pathlib import Path, PurePosixPath

CASE_INSENSITIVE_FS = True  # APFS default on macOS; matching is conservative either way

SECRET_GLOBS: tuple[str, ...] = (
    "**/.env",
    "**/.env.*",
    "**/.envrc",
    "**/.netrc",
    "**/.pypirc",
    "**/*.pem",
    "**/*.key",
    "**/*.p12",
    "**/*.pfx",
    "**/id_rsa*",
    "**/id_ed25519*",
    "**/secrets/**",
    "**/*credentials*.json",
    "**/credentials",
    "**/*.credentials",
    ".factory/operator/tokens/**",
)


def fold(path: str) -> str:
    return path.casefold() if CASE_INSENSITIVE_FS else path


def normalize_rel(path: str) -> str | None:
    """Project-relative POSIX path, or None if absolute / escaping with '..'."""
    if not path or "\x00" in path:
        return None
    p = PurePosixPath(path.replace("\\", "/"))
    if p.is_absolute() or ".." in p.parts or path.startswith("~"):
        return None
    out = p.as_posix()
    return "" if out == "." else out


@functools.lru_cache(maxsize=1024)
def _compile(pattern: str) -> re.Pattern[str]:
    g, i, out = fold(pattern), 0, []
    while i < len(g):
        if g.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif g.startswith("/**", i) and i + 3 == len(g):
            out.append("(?:/.*)?")
            i += 3
        elif g.startswith("**", i):
            out.append(".*")
            i += 2
        elif g[i] == "*":
            out.append("[^/]*")
            i += 1
        elif g[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(g[i]))
            i += 1
    return re.compile("".join(out))


def match(rel: str, pattern: str) -> bool:
    return _compile(pattern).fullmatch(fold(rel)) is not None


def match_any(rel: str, patterns: Iterable[str]) -> bool:
    return any(match(rel, p) for p in patterns)


def is_secret(rel: str, extra: Iterable[str] = ()) -> bool:
    return match_any(rel, (*SECRET_GLOBS, *extra))


def resolve_inside(root: Path, raw: str, cwd: str | Path | None = None) -> str | None:
    """Resolve `raw` (relative to cwd, symlinks followed) and return the project-relative
    path, or None if it lands outside `root`. Comparison is case-folded."""
    p = Path(raw).expanduser()
    if not p.is_absolute():
        p = Path(cwd or root) / p
    try:
        resolved = p.resolve()
    except OSError:
        resolved = Path(os.path.abspath(p))
    root_r = root.resolve()
    try:
        return resolved.relative_to(root_r).as_posix()
    except ValueError:
        pass
    # case-insensitive filesystems: `/Users/X/Proj/.Factory` is inside `/Users/x/proj`
    rs, ro = fold(resolved.as_posix()), fold(root_r.as_posix())
    if rs == ro:
        return ""
    if rs.startswith(ro + "/"):
        return resolved.as_posix()[len(ro) + 1 :]
    return None
