"""One instruction source, a file per agent (G11, ADR-0080, design 20 §3.1): `factory agents render
[--check]`.

The canon is `src/mlops_factory/agents/instructions/contract.md`. Lines outside a block go to every target; a
block `<!-- for: <target>[, <target>] -->` ... `<!-- end -->` goes only to the targets it names. Targets:

- `claude_md` -> `CLAUDE.md` (Claude Code), at most 120 lines (the existing rule, tests/unit/test_docs.py);
- `agents_md` -> `AGENTS.md` (OpenAI Codex, OpenCode), under 16 KiB (Codex reads at most 32 KiB of AGENTS.md
  files in total; the margin leaves room for nested files).

Further generated files (an agent's settings, hook or plugin; G12, G13) register in `EXTRA` as (path, text
function). `check` lists every generated file that is missing or differs from what the canon gives, and
every limit broken; `write` writes them. A generated file is never edited by hand: `--check` fails on it.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path

from mlops_factory.canonical import digest_bytes
from mlops_factory.pathrules import normalize_rel

SOURCE = "src/mlops_factory/agents/instructions/contract.md"
# the digest of each file as last generated: a file that matches neither it nor the new text was hand-edited
MANIFEST = "src/mlops_factory/agents/instructions/generated.json"
TARGETS: dict[str, str] = {"claude_md": "CLAUDE.md", "agents_md": "AGENTS.md"}
MAX_CLAUDE_MD_LINES = 120
MAX_AGENTS_MD_BYTES = 16 * 1024
OPEN = re.compile(r"^<!-- for: ([a-z_]+(?:\s*,\s*[a-z_]+)*) -->$")
CLOSE = "<!-- end -->"
# further generated files: path -> function of the project root returning the file's text (G12, G13)
EXTRA: dict[str, Callable[[Path], str]] = {}


def _register() -> None:
    from mlops_factory.agents import codex

    EXTRA.setdefault(".codex/hooks.json", codex.hooks_json)  # G12
    EXTRA.setdefault(".codex/hooks/factory_guard.sh", codex.hook_shim)
    from mlops_factory.agents import opencode

    EXTRA.setdefault(opencode.PLUGIN_PATH, opencode.plugin_js)  # G13
    EXTRA.setdefault("opencode.json", opencode.config_json)


_register()


class RenderError(ValueError):
    pass


def _blocks(text: str, target: str) -> str:
    out: list[str] = []
    current: set[str] | None = None
    for n, line in enumerate(text.split("\n"), start=1):
        m = OPEN.match(line)
        if m:
            if current is not None:
                raise RenderError(f"{SOURCE}:{n}: a block opens inside another block")
            current = {t.strip() for t in m.group(1).split(",")}
            unknown = current - set(TARGETS)
            if unknown:
                raise RenderError(f"{SOURCE}:{n}: unknown target(s) {sorted(unknown)}")
            continue
        if line == CLOSE:
            if current is None:
                raise RenderError(f"{SOURCE}:{n}: `{CLOSE}` without a block")
            current = None
            continue
        if line.startswith("<!-- for:"):
            raise RenderError(f"{SOURCE}:{n}: malformed block line")
        if current is None or target in current:
            out.append(line)
    if current is not None:
        raise RenderError(f"{SOURCE}: a block is not closed")
    return "\n".join(out)


def render(root: Path) -> dict[str, str]:
    """{path: text} of every generated file."""
    text = (root / SOURCE).read_text(encoding="utf-8")
    out = {path: _blocks(text, target) for target, path in TARGETS.items()}
    for path, make in EXTRA.items():
        out[path] = make(root)
    return out


def _target(root: Path, rel: str) -> Path:
    """A generated file's path: relative, inside the project, and not a link (G11 review)."""
    norm = normalize_rel(rel)
    if norm is None or norm != rel or not rel:
        raise RenderError(f"generated path {rel!r} is not a plain project-relative path")
    p = root / rel
    if p.is_symlink():
        raise RenderError(f"{rel} is a symbolic link; a generated file is written only as a regular file")
    return p


def _manifest(root: Path) -> dict[str, str]:
    try:
        data = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else {}


def limits(files: dict[str, str]) -> list[str]:
    out = []
    claude = files.get("CLAUDE.md")
    if claude is not None and len(claude.splitlines()) > MAX_CLAUDE_MD_LINES:
        out.append(f"CLAUDE.md has {len(claude.splitlines())} lines (at most {MAX_CLAUDE_MD_LINES})")
    agents = files.get("AGENTS.md")
    if agents is not None and len(agents.encode("utf-8")) >= MAX_AGENTS_MD_BYTES:
        out.append(f"AGENTS.md has {len(agents.encode('utf-8'))} bytes (under {MAX_AGENTS_MD_BYTES})")
    return out


def check(root: Path) -> list[str]:
    """Every generated file that is missing or differs (byte for byte), every limit broken, and a manifest
    that does not name what the canon gives (empty: all current)."""
    files = render(root)
    out = limits(files)
    for path, text in sorted(files.items()):
        p = _target(root, path)
        if not p.is_file():
            out.append(f"{path} is missing: run `factory agents render`")
        elif p.read_bytes() != text.encode("utf-8"):
            out.append(f"{path} differs from {SOURCE}: edit the source, then run `factory agents render`")
    want = {path: digest_bytes(text.encode("utf-8")) for path, text in files.items()}
    if _manifest(root) != want:
        out.append(f"{MANIFEST} does not record the generated files: run `factory agents render`")
    return out


def write(root: Path, *, force: bool = False) -> list[str]:
    """Write the generated files that differ, and the manifest. Refuse when a limit is broken, or when a
    generated file was edited by hand since the last render (its bytes match neither the manifest nor the
    new text) unless `force`: the hand edit belongs in the canon (G11 review). Returns the paths written."""
    files = render(root)
    broken = limits(files)
    if broken:
        raise RenderError("; ".join(broken))
    recorded = _manifest(root)
    edited = []
    for path, text in sorted(files.items()):
        p = _target(root, path)
        if p.is_file():
            cur = p.read_bytes()
            if cur != text.encode("utf-8") and digest_bytes(cur) != recorded.get(path):
                edited.append(path)
    if edited and not force:
        raise RenderError(
            f"edited by hand since the last render: {edited}; move the change into {SOURCE}"
            " (or pass --force to discard it)"
        )
    written = []
    for path, text in sorted(files.items()):
        p = _target(root, path)
        if p.is_file() and p.read_bytes() == text.encode("utf-8"):
            continue
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(text.encode("utf-8"))
        written.append(path)
    want = {path: digest_bytes(text.encode("utf-8")) for path, text in files.items()}
    if _manifest(root) != want:
        (root / MANIFEST).write_text(json.dumps(want, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        written.append(MANIFEST)
    return written
