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
    """44 planned tasks plus the explicitly added H06 (ADR-0014), O02-O03 (ADR-0018), the M2/M3
    regression tasks T02-T03 (ADR-0033), the M3 acceptance tasks G04 and U07 (ADR-0034), S07 (keyed record
    digests, review of U06), the explainability tasks E01-E04 (ADR-0042) and the M4 additions S08, S09,
    H07 and T04 (ADR-0048), the M5 additions H08 and T05 (ADR-0059), and the M6 tasks K01-K04 and T06
    (ADR-0066), and the 28 M7 tasks (ADR-0067: Z01, H09, C03, M01-M03, V01-V04, J01-J05, N01-N03,
    Y01-Y07, Q05, K05, T07), and the seven M8 tasks (ADR-0072: H10, Y08-Y11, K06, T08),
    and the fourteen M9 tasks (ADR-0073: H11, Y12-Y20, Y22, Y23, K07, T09; Y21 was withdrawn),
    and the fifteen M10 tasks (ADR-0074, ADR-0075: H12, Y24-Y30, K08, K09, H13, K10, K11, K12, T10),
    and the ten M11 tasks (ADR-0076: H14, A01-A07, K13, T11),
    and the eleven M12 tasks (ADR-0077: H15, Y31-Y38, K14, T12),
    and the fifty-two M13-M18 tasks (ADR-0078..0081: H16, G05-G15, I01-I12, K15-K20, P02-P09,
    V05-V12, T13-T18),
    and the twenty-nine M19-M22 tasks (ADR-0085..0088: H17, K21, G16, D04-D08, Y39-Y43, V13-V18,
    A08-A13, T19-T22)."""
    text = "".join(p.read_text() for p in sorted((ROOT / "docs/dev/plan").glob("m[0-9]*.md")))
    ids = re.findall(r"^## ([A-Z][0-9]{2}):", text, re.M)
    assert len(ids) == len(set(ids)) == 233
    added = {"H06", "O02", "O03", "T02", "T03", "G04", "U07", "E01"}
    added |= {"E04", "S08", "S09", "H07", "T04", "H08", "T05"}
    assert added <= set(ids)
