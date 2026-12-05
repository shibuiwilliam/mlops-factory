"""K17: the English editions of the user's entry documents (README, getting started, the overview).

K17-S1: they pass the freshness and correspondence check, and the commands and paths they show are the
original's (scripts/dev/doc_i18n.py); the Japanese README points to the English one and back.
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
ENTRY = ("README.en.md", "docs/en/MLOPS_FACTORY.md", "docs/en/user/guides/getting-started.md")


def test_k17_s1_the_entry_editions_are_fresh_and_faithful() -> None:
    m = load()
    for path in ENTRY:
        r = m.check(path, ROOT)
        assert (r.state, r.problems) == ("fresh", []), (path, r.state, r.problems)


def test_k17_s1_the_readmes_point_to_each_other() -> None:
    assert "README.en.md" in (ROOT / "README.md").read_text(encoding="utf-8")
    assert "](README.md)" in (ROOT / "README.en.md").read_text(encoding="utf-8")
