"""ADR-0002: split documents stay small, linked and complete."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
LINK = re.compile(r"\]\(([^)#\s]+)(?:#[^)]*)?\)")
DOCS = [
    ROOT / "README.md",
    ROOT / "DEVELOPMENT.md",
    ROOT / "CLAUDE.md",
    *sorted((ROOT / "docs").rglob("*.md")),
]


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: str(p.relative_to(ROOT)))
def test_relative_links_resolve(doc: Path) -> None:
    for target in LINK.findall(doc.read_text(encoding="utf-8")):
        if target.startswith(("http://", "https://", "mailto:")):
            continue
        assert (doc.parent / target).resolve().exists(), f"{doc.name}: broken link {target}"


def test_entry_documents_stay_short() -> None:
    assert len((ROOT / "CLAUDE.md").read_text().splitlines()) <= 120
    assert len((ROOT / "docs/dev/PLAN.md").read_text().splitlines()) <= 80


def test_all_planned_tasks_survive_the_split() -> None:
    """Every planned task keeps its heading: the plan headings and the task definitions are the same set
    (ADR-0089; before, a hand-written count that every planning change had to edit)."""
    text = "".join(p.read_text() for p in sorted((ROOT / "docs/dev/plan").glob("m[0-9]*.md")))
    ids = re.findall(r"^## ([A-Z][0-9]{2}):", text, re.M)
    assert len(ids) == len(set(ids))
    defined = {p.stem for p in (ROOT / "tasks").glob("*.yaml")}
    assert set(ids) == defined
    assert len(ids) >= 233  # the number planned up to M22: no earlier task may disappear
    added = {"H06", "O02", "O03", "T02", "T03", "G04", "U07", "E01"}
    added |= {"E04", "S08", "S09", "H07", "T04", "H08", "T05"}
    assert added <= set(ids)
