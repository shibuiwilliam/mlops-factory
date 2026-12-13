"""V18 (M20): the documents and the working rules follow the rename of the six cases to `<case>_demo` (ADR-0086).

V18-S1  1. No user or developer document tells the reader to give an old case name (`anomaly`, `fraud`, ...) as input:
           not after `--case`, `CASE=`, `scripts/user/case_sample_request.py`, `tune|experiment|temporal run`, or
           `?project=`. (The data cards of the old names are generated records of old runs and are the only exemption.)
        2. Every case guide passes its own `<case>_demo` id to the commands, and the tables of ids in the documents are the
           ids of the code (`caseids.ACTIVE_CASES`).
        3. The documents say what the rename means: old names are refused as input, old records are read under the new
           case, a candidate or holdout frozen under an old name needs a new freeze (re-freezing a holdout is a person's
           operation), and the holdout count carries over.
        4. Every English edition of the changed documents is fresh and faithful (`scripts/dev/doc_i18n.py`), and the
           six new data cards have editions.
        5. `CLAUDE.md` and `AGENTS.md` are what the canon (`contract.md`) renders, within their line and size caps, and
           carry the new ids.

Each scanner is a small pure function so that the self-checks at the end show that it fails on a doctored input.
Nothing here uses the network or starts a process.
"""

# ruff: noqa: E501  (prose lines of the docstring and the long literals of the tables)

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path
from typing import Any

import pytest

from mlops_factory import caseids
from mlops_factory.agents import render

ROOT = Path(__file__).resolve().parents[2]
OLD = ("anomaly", "fraud", "forecast", "recommendation", "vision", "nlp")
NEW = tuple(f"{c}_demo" for c in OLD)
_OLD_ALT = "|".join(OLD)

# The places where a case name is given as input. An id (`fraud_demo`) never matches: `_` continues the word.
INPUT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("--case", re.compile(rf"--case[ =]({_OLD_ALT})(?![\w-])")),
    ("CASE=", re.compile(rf"\bCASE=({_OLD_ALT})(?![\w-])")),
    ("case_sample_request", re.compile(rf"case_sample_request\.py\s+({_OLD_ALT})(?![\w-])")),
    ("positional run", re.compile(rf"factory\s+(?:tune|experiment|temporal)\s+run\s+({_OLD_ALT})(?![\w-])")),
    ("?project=", re.compile(rf"\?project=({_OLD_ALT})(?![\w-])")),
)


def _load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


I18N = _load("v18_doc_i18n", ROOT / "scripts/dev/doc_i18n.py")


def text(path: str | Path) -> str:
    return (ROOT / path).read_text(encoding="utf-8")


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def old_name_cards() -> set[str]:
    """The generated data cards of the old names (records of runs made before the rename)."""
    return {f"docs/user/cards/data/{c}.md" for c in OLD} | {f"docs/en/user/cards/data/{c}.md" for c in OLD}


def scanned_documents() -> list[Path]:
    """Every document that may tell a reader what to type: the entrances, the overview, the developer documents, the
    user documents, the design, and their English editions."""
    roots = [
        "README.md",
        "README.en.md",
        "MLOPS_FACTORY.md",
        "ARCHITECTURE.md",
        "DEVELOPMENT.md",
    ]
    out = [ROOT / p for p in roots]
    for base in ("docs/user", "docs/design", "docs/en"):
        out += sorted((ROOT / base).rglob("*.md"))
    skip = old_name_cards()
    return [p for p in out if rel(p) not in skip]


def old_input_problems(body: str, name: str) -> list[str]:
    """Where `body` gives an old case name as input (one problem per place)."""
    out = []
    for no, line in enumerate(body.splitlines(), 1):
        for label, pattern in INPUT_PATTERNS:
            for m in pattern.finditer(line):
                out.append(f"{name}:{no}: old name {m.group(1)!r} as input ({label})")
    return out


def table_ids(body: str) -> list[str]:
    """The ids named in the first column of a table row (`| `x_demo` |` or `| x_demo ...`), in order, deduplicated."""
    ids = re.findall(rf"^\|\s*`?({_OLD_ALT})_demo`?(?=[\s|])", body, flags=re.M)
    return list(dict.fromkeys(f"{c}_demo" for c in ids))


def cap_problems(files: dict[str, str]) -> list[str]:
    out = []
    if len(files["CLAUDE.md"].splitlines()) > render.MAX_CLAUDE_MD_LINES:
        out.append("CLAUDE.md has too many lines")
    if len(files["AGENTS.md"].encode("utf-8")) >= render.MAX_AGENTS_MD_BYTES:
        out.append("AGENTS.md is too large")
    return out


# ----------------------------------------------------------------------------------------------------- S1.1


def test_no_document_gives_an_old_case_name_as_input() -> None:
    problems: list[str] = []
    for path in scanned_documents():
        problems += old_input_problems(path.read_text(encoding="utf-8"), rel(path))
    assert problems == []


def test_the_english_user_documents_are_scanned_too() -> None:
    names = {rel(p) for p in scanned_documents()}
    assert {"README.en.md", "docs/en/MLOPS_FACTORY.md", "docs/en/user/guides/getting-started.md"} <= names
    assert "docs/user/cards/data/fraud_demo.md" in names  # the card of the new id is scanned
    assert "docs/user/cards/data/fraud.md" not in names  # the only exemption: a record of an old run


# ----------------------------------------------------------------------------------------------------- S1.2


@pytest.mark.parametrize("case", OLD)
def test_each_case_guide_passes_its_own_new_id(case: str) -> None:
    body = text(f"docs/user/guides/cases/{case}.md")
    for command in (f"--case {case}_demo", f"CASE={case}_demo", f"case_sample_request.py {case}_demo"):
        assert command in body, command
    assert body.splitlines()[0].startswith(f"# {case}_demo")
    assert f"`.factory/work/{case}_demo`" in body


def test_the_case_tables_of_the_documents_are_the_ids_of_the_code() -> None:
    assert caseids.ACTIVE_CASES == NEW
    for path in (
        "docs/design/04-cases-data.md",
        "MLOPS_FACTORY.md",
        "docs/user/guides/cases/README.md",
        "docs/en/MLOPS_FACTORY.md",
        "docs/en/design/04-cases-data.md",
        "docs/en/user/guides/cases/README.md",
    ):
        assert table_ids(text(path)) == list(caseids.ACTIVE_CASES), path


@pytest.mark.parametrize("case", NEW)
def test_the_contract_pipeline_and_card_of_each_documented_id_exist(case: str) -> None:
    assert (ROOT / f"contracts/cases/{case}/evaluation.yaml").is_file()
    assert (ROOT / f"pipelines/{case}/pipeline.yaml").is_file()
    assert (ROOT / f"docs/user/cards/data/{case}.md").is_file()


def test_the_makefile_default_and_the_documented_default_agree() -> None:
    makefile = text("Makefile")
    assert "CASE ?= anomaly_demo" in makefile
    assert "`CASE`の既定は`anomaly_demo`" in text("docs/design/11-commands.md")
    assert "the default of CASE is anomaly_demo" in text("docs/en/design/11-commands.md").replace("`", "")


# ----------------------------------------------------------------------------------------------------- S1.3

MEANING = (
    # (document, phrases that must all be present)
    (
        "docs/user/guides/cases/README.md",
        ("旧名", "拒否", "refreeze", "上限 10 候補", "新しい ID で固定し直"),
    ),
    ("MLOPS_FACTORY.md", ("旧名", "拒否", "refreeze", "固定し直")),
    ("README.md", ("旧名", "拒否", "固定し直")),
    ("docs/design/04-cases-data.md", ("ADR-0086", "caseids.py", "ACTIVE_CASES", "旧名", "書き換えない")),
    ("docs/design/06-evaluation.md", ("ADR-0086", "refreeze", "evaluation_owner", "数え直さない")),
    ("docs/design/11-commands.md", ("`<case>_demo`", "旧名を渡すと")),
    ("DEVELOPMENT.md", ("ACTIVE_CASES", "parse_input", "ADR-0086")),
    ("ARCHITECTURE.md", ("ACTIVE_CASES", "ADR-0086")),
)
MEANING_EN = (
    (
        "docs/en/user/guides/cases/README.md",
        ("old names", "refused", "refreeze", "limit 10 candidates", "Freeze them again"),
    ),
    ("docs/en/MLOPS_FACTORY.md", ("old names", "refused", "refreeze", "freeze them again")),
    ("README.en.md", ("old names", "refused", "freeze them again")),
    (
        "docs/en/design/04-cases-data.md",
        ("ADR-0086", "caseids.py", "ACTIVE_CASES", "old names", "not rewritten"),
    ),
    (
        "docs/en/design/06-evaluation.md",
        ("ADR-0086", "refreeze", "evaluation_owner", "does not restart the count"),
    ),
    ("docs/en/design/11-commands.md", ("`<case>_demo`", "An old name is refused")),
    ("docs/en/DEVELOPMENT.md", ("ACTIVE_CASES", "parse_input", "ADR-0086")),
    ("docs/en/ARCHITECTURE.md", ("ACTIVE_CASES", "ADR-0086")),
)


@pytest.mark.parametrize(
    ("path", "phrases"), MEANING + MEANING_EN, ids=lambda v: v if isinstance(v, str) else ""
)
def test_the_documents_say_what_the_rename_means(path: str, phrases: tuple[str, ...]) -> None:
    body = text(path)
    assert [p for p in phrases if p not in body] == []


def test_no_document_says_the_rename_was_verified_by_a_rerun_it_did_not_have() -> None:
    """The guides' marks (◎ ○ △) include runs made under old names; the documents say so and do not claim a rerun."""
    for path in (
        "docs/user/guides/samples.md",
        "docs/user/guides/advanced.md",
        "docs/en/user/guides/samples.md",
    ):
        body = text(path)
        assert "改名の前" in body or "before the rename" in body, path
        assert "再実行した記録ではありません" in body or "not records of runs under the new IDs" in body, path


# ----------------------------------------------------------------------------------------------------- S1.4

# The documents V18 changed (the entrances, the overview, the design and user documents) and the new cards.
EDITION_ORIGINALS = [
    "README.md",
    "MLOPS_FACTORY.md",
    "ARCHITECTURE.md",
    "DEVELOPMENT.md",
    *[f"docs/user/cards/data/{c}.md" for c in NEW],
    *[f"docs/user/guides/cases/{c}.md" for c in OLD],
    "docs/user/guides/cases/README.md",
    "docs/user/guides/samples.md",
    "docs/user/guides/advanced.md",
    "docs/user/guides/getting-started.md",
    "docs/user/guides/console.md",
    "docs/user/guides/tuning.md",
    "docs/design/04-cases-data.md",
    "docs/design/06-evaluation.md",
    "docs/design/11-commands.md",
]


@pytest.mark.parametrize("original", EDITION_ORIGINALS)
def test_the_english_edition_of_a_changed_document_is_fresh_and_faithful(original: str) -> None:
    edition = I18N.edition_of(original)
    assert edition is not None and (ROOT / edition).is_file(), original
    report = I18N.check(edition)
    assert (report.state, report.problems) == ("fresh", []), edition


def test_every_edition_in_the_repository_is_fresh() -> None:
    assert [(r.path, r.state) for r in I18N.status() if r.state != "fresh"] == []


# ----------------------------------------------------------------------------------------------------- S1.5


def test_the_generated_files_are_what_the_canon_renders() -> None:
    assert render.check(ROOT) == []


def test_the_generated_files_are_within_their_line_and_size_caps() -> None:
    files = render.render(ROOT)
    assert cap_problems(files) == []
    assert len((ROOT / "CLAUDE.md").read_text(encoding="utf-8").splitlines()) <= 120
    assert len((ROOT / "AGENTS.md").read_bytes()) < 16 * 1024


@pytest.mark.parametrize(
    "path", ["src/mlops_factory/agents/instructions/contract.md", "CLAUDE.md", "AGENTS.md"]
)
def test_the_working_rules_name_the_new_ids_and_say_old_names_are_refused(path: str) -> None:
    body = text(path)
    assert [c for c in NEW if c not in body] == []
    assert "ADR-0086" in body
    assert "拒否" in body and "再固定は人の操作" in body
    assert not re.search(r"anomaly / fraud / forecast / recommendation / vision / nlp", body)


# ----------------------------------------------------------------------------------------------------- self-checks


@pytest.mark.parametrize(
    "line",
    [
        "uv run factory pipeline run --case anomaly",
        "uv run factory data split --case=fraud",
        "make smoke CASE=nlp PROFILE=lite",
        "make demo CASE=vision",
        "uv run --frozen python scripts/user/case_sample_request.py forecast > /tmp/req.json",
        "uv run factory tune run recommendation --request r1",
        "uv run factory experiment run anomaly --proposer claude",
        "uv run factory temporal run fraud",
        "http://127.0.0.1:8300/?project=anomaly&model=iforest",
    ],
)
def test_self_check_the_scanner_catches_an_old_name_as_input(line: str) -> None:
    assert len(old_input_problems(line, "x")) == 1


@pytest.mark.parametrize(
    "line",
    [
        "uv run factory pipeline run --case anomaly_demo",
        "make smoke CASE=nlp_demo PROFILE=lite",
        "scripts/user/case_sample_request.py vision_demo",
        "uv run factory tune run forecast_demo --request r1",
        "?project=fraud_demo&model=hgb",
        "The old name `anomaly` is refused as input.",
        "uv run factory serve --candidate anomaly-latest --port 8101",
        "req-anomaly-1 and res-anomaly-base are free strings",
    ],
)
def test_self_check_the_scanner_lets_the_new_ids_and_the_prose_through(line: str) -> None:
    assert old_input_problems(line, "x") == []


def test_self_check_the_table_reader_reads_ids_and_ignores_the_rest() -> None:
    body = (
        "| `anomaly_demo` | x |\n| fraud_demo 要確認取引 | y |\n| anomaly | z |\n| `anomaly_demo` | again |\n"
    )
    assert table_ids(body) == ["anomaly_demo", "fraud_demo"]


def test_self_check_the_caps_are_enforced() -> None:
    ok = {"CLAUDE.md": "x\n" * 120, "AGENTS.md": "x" * 100}
    assert cap_problems(ok) == []
    assert cap_problems({**ok, "CLAUDE.md": "x\n" * 121}) == ["CLAUDE.md has too many lines"]
    assert cap_problems({**ok, "AGENTS.md": "x" * 16 * 1024}) == ["AGENTS.md is too large"]


def test_self_check_a_stale_edition_is_reported(tmp_path: Path) -> None:
    original = tmp_path / "docs" / "user" / "x.md"
    original.parent.mkdir(parents=True)
    original.write_text("# x\n", encoding="utf-8")
    edition = tmp_path / "docs" / "en" / "user" / "x.md"
    edition.parent.mkdir(parents=True)
    edition.write_text(
        "<!-- translation-of: docs/user/x.md sha256:" + "0" * 64 + " -->\n\n# x\n", encoding="utf-8"
    )
    assert I18N.check("docs/en/user/x.md", tmp_path).state == "stale"
