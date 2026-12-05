"""K19: the English editions of the design documents (docs/en/design/**).

K19-S1: every design document has its edition and passes the freshness and correspondence check; the
edition keeps the original's structure (the same number of headings at each level), so a specification
section cannot silently become a statement of what is implemented or disappear.
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path


def load():
    """scripts/dev/doc_i18n.py, the K16 checker (loaded by path: scripts/ is not a package)."""
    if "k16_doc_i18n" not in sys.modules:
        tool = Path(__file__).resolve().parents[2] / "scripts" / "dev" / "doc_i18n.py"
        spec = importlib.util.spec_from_file_location("k16_doc_i18n", tool)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules["k16_doc_i18n"] = module
        spec.loader.exec_module(module)
    return sys.modules["k16_doc_i18n"]


ROOT = Path(__file__).resolve().parents[2]


def _headings(text: str, m: object) -> list[int]:
    plain = m.FENCE.sub(" ", text)  # type: ignore[attr-defined]
    return [len(h) for h in re.findall(r"^(#{1,6}) ", plain, re.M)]


def test_k19_s1_every_design_document_has_a_fresh_faithful_edition() -> None:
    m = load()
    originals = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "docs" / "design").rglob("*.md"))
    assert originals
    for original in originals:
        target = m.edition_of(original)
        r = m.check(target, ROOT)
        assert (r.state, r.problems) == ("fresh", []), (target, r.state, r.problems)
        source = (ROOT / original).read_text(encoding="utf-8")
        edition = m.body((ROOT / target).read_text(encoding="utf-8"))
        assert _headings(edition, m) == _headings(source, m), target
