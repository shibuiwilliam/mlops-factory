"""English editions of the documents: where they live, whether they are fresh, and what must match (K16).

The Japanese originals stay canonical (ADR-0081). An English edition is an ADDED file:

| original | English edition |
|---|---|
| README.md | README.en.md |
| MLOPS_FACTORY.md, DEVELOPMENT.md, ARCHITECTURE.md | docs/en/<same name> |
| docs/README.md | docs/en/docs-map.md |
| docs/user/<rest>, docs/design/<rest> | docs/en/user/<rest>, docs/en/design/<rest> |

Every edition starts with a header naming its original and the sha256 of the original's bytes when it was
translated, `<!-- translation-of: <path> sha256:<hex> -->` (or `derived-from:` for a guide written from an
original rather than translated line by line, e.g. docs/en/CONTRIBUTING.md). `docs/en/README.md` holds these
rules and the term table and has no header.

    uv run python scripts/dev/doc_i18n.py status [--strict]

lists every edition: `fresh`, `stale` (the original changed since; retranslate and update the digest) or a
problem (no header, a missing original, a mismatch). The ordinary checks never fail on `stale`: a changed
original is reported, not refused. `--strict` (before publishing) fails on `stale` too. A translation must
keep the original's fenced code blocks, inline code spans and URLs byte for byte (commands, paths, numbers
and markers live there), and every relative link must resolve. Checking the English prose itself is a
person's job.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[2]
RULES_FILE = "docs/en/README.md"
HEADER = re.compile(r"^<!-- (translation-of|derived-from): (\S+) sha256:([0-9a-f]{64}) -->$")
FENCE = re.compile(r"^(```|~~~)[^\n]*\n.*?^\1[ \t]*$", re.M | re.S)
INLINE = re.compile(r"(`+)(?!`)(.+?)(?<!`)\1(?!`)", re.S)
URL = re.compile(r"https?://[^\s)>\]\"'`]+")
LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")

# original -> English edition (exact files first, then prefixes)
EXACT: dict[str, str] = {
    "README.md": "README.en.md",
    "MLOPS_FACTORY.md": "docs/en/MLOPS_FACTORY.md",
    "DEVELOPMENT.md": "docs/en/DEVELOPMENT.md",
    "ARCHITECTURE.md": "docs/en/ARCHITECTURE.md",
    "docs/README.md": "docs/en/docs-map.md",
}
PREFIXES: tuple[tuple[str, str], ...] = (("docs/user/", "docs/en/user/"), ("docs/design/", "docs/en/design/"))


def edition_of(original: str) -> str | None:
    """The English edition's path of an original (None when the original has none by the rules)."""
    if original in EXACT:
        return EXACT[original]
    for src, dst in PREFIXES:
        if original.startswith(src) and original.endswith(".md"):
            return dst + original[len(src) :]
    return None


def originals(root: Path = ROOT) -> list[str]:
    """Every original that the rules give an English edition (the translation scope)."""
    out = [p for p in EXACT if (root / p).is_file()]
    for src, _dst in PREFIXES:
        out += sorted(p.relative_to(root).as_posix() for p in (root / src).rglob("*.md"))
    return out


def editions(root: Path = ROOT) -> list[str]:
    """Every English edition file present (README.en.md and docs/en/**/*.md but the rules file)."""
    out = ["README.en.md"] if (root / "README.en.md").is_file() else []
    base = root / "docs" / "en"
    if base.is_dir():
        out += sorted(p.relative_to(root).as_posix() for p in base.rglob("*.md"))
    return [p for p in out if p != RULES_FILE]


def strip_code(text: str) -> str:
    """The text without fenced blocks and inline code (where links and prose live)."""
    return INLINE.sub(" ", FENCE.sub(" ", text))


def literals(text: str) -> Counter[str]:
    """The fenced code blocks, inline code spans and URLs of a document, as a multiset."""
    blocks = [m.group(0) for m in FENCE.finditer(text)]
    rest = FENCE.sub(" ", text)
    spans = [m.group(2) for m in INLINE.finditer(rest)]
    # a sentence's closing punctuation is not part of the URL (English puts a full stop right after it)
    urls = [u.rstrip(".,;:!?") for u in URL.findall(INLINE.sub(" ", rest))]
    return Counter([f"fence:{b}" for b in blocks] + [f"code:{s}" for s in spans] + [f"url:{u}" for u in urls])


def body(text: str) -> str:
    """An edition without its two header lines."""
    lines = text.split("\n")
    return "\n".join(lines[2:]) if lines and HEADER.match(lines[0]) else text


def broken_links(path: str, text: str, root: Path = ROOT) -> list[str]:
    """Relative links of `path` that do not resolve to a file or directory (anchors and URLs aside)."""
    out = []
    here = PurePosixPath(path).parent
    for target in LINK.findall(strip_code(text)):
        if target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        rel = target.split("#", 1)[0]
        if not rel:
            continue
        resolved = Path(root, *(here / rel).parts)
        if not resolved.exists():
            out.append(target)
    return out


@dataclass
class Report:
    path: str
    state: str  # fresh | stale | problem
    original: str | None = None
    problems: list[str] = field(default_factory=list)


def check(path: str, root: Path = ROOT) -> Report:
    """The state of one English edition."""
    text = (root / path).read_text(encoding="utf-8")
    first = text.split("\n", 1)[0]
    m = HEADER.match(first)
    if m is None:
        return Report(path, "problem", None, ["no translation header on the first line"])
    kind, original, digest = m.groups()
    report = Report(path, "fresh", original)
    src = root / original
    if not src.is_file():
        report.state, report.problems = "problem", [f"the original {original} does not exist"]
        return report
    if kind == "translation-of":
        if edition_of(original) != path:
            report.problems.append(f"{original}'s English edition is {edition_of(original)}, not {path}")
        diff = literals(src.read_text(encoding="utf-8")) - literals(body(text))
        extra = literals(body(text)) - literals(src.read_text(encoding="utf-8"))
        if diff or extra:
            shown = sorted(diff)[:3] + sorted(extra)[:3]
            report.problems.append(
                f"code, commands, paths or URLs differ from the original: {len(diff)} missing, "
                f"{len(extra)} added (e.g. {[s[:60] for s in shown]})"
            )
    links = broken_links(path, text, root)
    if links:
        report.problems.append(f"links that do not resolve: {links[:5]}")
    if report.problems:
        report.state = "problem"
    elif hashlib.sha256(src.read_bytes()).hexdigest() != digest:
        report.state = "stale"
    return report


def status(root: Path = ROOT) -> list[Report]:
    """The state of every English edition, plus every original of the scope that has none."""
    reports = [check(p, root) for p in editions(root)]
    present = {r.path for r in reports}
    for original in originals(root):
        target = edition_of(original)
        if target is not None and target not in present:
            reports.append(Report(target, "missing", original, [f"no English edition of {original}"]))
    return reports


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    sub = parser.add_subparsers(dest="command", required=True)
    st = sub.add_parser("status", help="list every English edition and its state")
    st.add_argument("--strict", action="store_true", help="also fail on stale and missing editions")
    args = parser.parse_args(argv)
    reports = status()
    for r in sorted(reports, key=lambda r: r.path):
        line = f"{r.state:8} {r.path}" + (f"  <- {r.original}" if r.original else "")
        print(line)
        for p in r.problems:
            print(f"         {p}")
    bad = [r for r in reports if r.state == "problem"]
    if args.strict:
        bad += [r for r in reports if r.state in ("stale", "missing")]
    counts = Counter(r.state for r in reports)
    print(f"{dict(sorted(counts.items()))}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
