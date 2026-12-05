"""K16: the English editions' places, freshness and what must match (scripts/dev/doc_i18n.py, ADR-0081).

K16-S1: an English edition names its original and the original's digest; a changed original is listed as
`stale` (the ordinary check does not fail on it; `--strict`, before publishing, does); the commands, paths,
numbers and markers (the original's code blocks, inline code and URLs) are byte for byte the original's.
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "scripts" / "dev" / "doc_i18n.py"


def load():
    if "k16_doc_i18n" not in sys.modules:
        spec = importlib.util.spec_from_file_location("k16_doc_i18n", TOOL)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules["k16_doc_i18n"] = module
        spec.loader.exec_module(module)
    return sys.modules["k16_doc_i18n"]


ORIGINAL = """# 手順

`make setup PROFILE=lite` を実行します。詳しくは[設計](../design/x.md)と https://example.com/a を見ます。

```bash
uv run factory doctor
```
"""


def _edition(
    original_text: str, body: str, *, digest: str | None = None, source: str = "docs/user/a.md"
) -> str:
    d = digest or hashlib.sha256(original_text.encode()).hexdigest()
    return f"<!-- translation-of: {source} sha256:{d} -->\n> English translation.\n\n{body}"


GOOD = """# Procedure

Run `make setup PROFILE=lite`. See the [design](../../design/x.md) and https://example.com/a.

```bash
uv run factory doctor
```
"""


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    (tmp_path / "docs" / "user").mkdir(parents=True)
    (tmp_path / "docs" / "design").mkdir(parents=True)
    (tmp_path / "docs" / "design" / "x.md").write_text("# x\n", encoding="utf-8")
    (tmp_path / "docs" / "user" / "a.md").write_text(ORIGINAL, encoding="utf-8")
    (tmp_path / "docs" / "en" / "user").mkdir(parents=True)
    return tmp_path


def _write(repo: Path, text: str) -> None:
    (repo / "docs" / "en" / "user" / "a.md").write_text(text, encoding="utf-8")


def test_k16_s1_a_faithful_edition_is_fresh(repo: Path) -> None:
    m = load()
    _write(repo, _edition(ORIGINAL, GOOD))
    r = m.check("docs/en/user/a.md", repo)
    assert (r.state, r.problems, r.original) == ("fresh", [], "docs/user/a.md")


def test_k16_s1_a_changed_original_is_listed_stale_not_failed(repo: Path) -> None:
    m = load()
    _write(repo, _edition(ORIGINAL, GOOD))
    (repo / "docs" / "user" / "a.md").write_text(ORIGINAL + "\n追記。\n", encoding="utf-8")
    assert m.check("docs/en/user/a.md", repo).state == "stale"


@pytest.mark.parametrize(
    ("body", "why"),
    [
        (GOOD.replace("PROFILE=lite", "PROFILE=standard"), "code"),
        (GOOD.replace("```bash\nuv run factory doctor\n```\n", ""), "code"),
        (GOOD.replace("https://example.com/a", "https://example.com/b"), "code"),
        (GOOD.replace("../../design/x.md", "../design/x.md"), "links"),
    ],
)
def test_k16_s1_a_changed_command_path_url_or_a_broken_link_is_a_problem(
    repo: Path, body: str, why: str
) -> None:
    m = load()
    _write(repo, _edition(ORIGINAL, body))
    r = m.check("docs/en/user/a.md", repo)
    assert r.state == "problem" and any(why in p for p in r.problems), r.problems


def test_k16_s1_no_header_or_a_missing_original_is_a_problem(repo: Path) -> None:
    m = load()
    _write(repo, GOOD)
    assert m.check("docs/en/user/a.md", repo).problems == ["no translation header on the first line"]
    _write(repo, _edition(ORIGINAL, GOOD, source="docs/user/gone.md"))
    assert m.check("docs/en/user/a.md", repo).state == "problem"


def test_k16_s1_the_places_follow_the_rules() -> None:
    m = load()
    assert m.edition_of("README.md") == "README.en.md"
    assert m.edition_of("docs/README.md") == "docs/en/docs-map.md"
    assert m.edition_of("docs/user/guides/x.md") == "docs/en/user/guides/x.md"
    assert m.edition_of("docs/design/01-purpose.md") == "docs/en/design/01-purpose.md"
    assert (
        m.edition_of("docs/dev/adr/0001.md") is None
    )  # ADRs, plans, handoffs and reports are not translated


def test_k16_s1_the_repository_editions_have_no_problem() -> None:
    """Every English edition in the repository has its header and the original's code, paths and URLs, and
    its links resolve. A stale edition is reported by `status`, not failed here."""
    m = load()
    problems = {r.path: r.problems for r in m.status(ROOT) if r.state == "problem"}
    assert not problems, problems
    assert (ROOT / m.RULES_FILE).is_file()
