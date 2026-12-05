"""K18: the English editions of the user's guides and runbooks (docs/en/user/**) and the documents map.

K18-S1: every file under docs/user has its edition; each passes the freshness and correspondence check; an
English user document refers to a development document only on a line marked "For developers" (the English
form of K08's rule for developer lines).
"""

from __future__ import annotations

import importlib.util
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
DEV_WORD = "for developers"  # matched case-insensitively


def _k08():
    if "k18_k08" not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            "k18_k08", ROOT / "tests" / "unit" / "test_k08_m10_docs.py"
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules["k18_k08"] = module
        spec.loader.exec_module(module)
    return sys.modules["k18_k08"]


def test_k18_s1_every_user_document_has_a_fresh_faithful_edition() -> None:
    m = load()
    originals = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "docs" / "user").rglob("*.md"))
    assert originals
    for original in [*originals, "docs/README.md"]:
        target = m.edition_of(original)
        r = m.check(target, ROOT)
        assert (r.state, r.problems) == ("fresh", []), (target, r.state, r.problems)


def test_k18_s1_english_user_documents_refer_to_development_documents_only_on_developer_lines() -> None:
    mention = _k08().DEV_MENTION
    bad = []
    for path in sorted((ROOT / "docs" / "en" / "user").rglob("*.md")):
        for no, line in enumerate(path.read_text(encoding="utf-8").splitlines()[2:], 3):
            if DEV_WORD in line.lower() or "開発者向け" in line:
                continue
            found = mention.findall(line)
            if found:
                bad.append(f"{path.relative_to(ROOT)}:{no}: {sorted(set(found))}")
    assert not bad, bad[:10]
