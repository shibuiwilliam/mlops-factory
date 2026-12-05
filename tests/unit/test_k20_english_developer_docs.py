"""K20: the English editions of the developer's entry documents and a contribution guide.

K20-S1: DEVELOPMENT and ARCHITECTURE have fresh, faithful editions (their commands and paths are the
original's, their links resolve); docs/en/CONTRIBUTING.md is derived from DEVELOPMENT.md, names its digest
and its links resolve.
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


def test_k20_s1_the_developer_editions_are_fresh_and_faithful() -> None:
    m = load()
    for path in ("docs/en/DEVELOPMENT.md", "docs/en/ARCHITECTURE.md"):
        r = m.check(path, ROOT)
        assert (r.state, r.problems) == ("fresh", []), (path, r.state, r.problems)


def test_k20_s1_the_contribution_guide_is_derived_from_development_and_fresh() -> None:
    m = load()
    text = (ROOT / "docs/en/CONTRIBUTING.md").read_text(encoding="utf-8")
    assert text.startswith("<!-- derived-from: DEVELOPMENT.md sha256:")
    r = m.check("docs/en/CONTRIBUTING.md", ROOT)
    assert (r.state, r.problems) == ("fresh", []), r.problems
