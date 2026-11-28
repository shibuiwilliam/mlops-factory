"""K10 (M10): the document inconsistencies that were fixed do not come back.

K10-S1
(a) The statement that freezing again gives the same digest is marked △ (not ○ or ◎) and says
    that it was not confirmed on a real machine: acceptance walkthrough 3.1, the case guide,
    getting-started and MLOPS_FACTORY.md. No record of a real re-freeze exists; the mechanism has
    a repository test.
(b) The README definition rows of ◎ and ○ carry no development reference. Nothing is exempt from
    the rule "development documents only on a 開発者向け line"; MLOPS_FACTORY.md is under that
    rule; the mark tables of the case guide and of advanced.md say what the README says.
(c) A （開発者向け：…） tag wraps a development reference only. The limitation stands before it
    (README rows 236 and 252, console.md, advanced.md), never inside it.
(d) console.md: the explanation-chip row is ◎ and cites the repository e2e (m9.spec.ts (1), Y23),
    no longer "a temporary spec". No document claims that Y22 was re-verified after the
    Operations.tsx wording fix: the evidence cannot show it (Y20 and Y22 share a code digest,
    Y23's differs).
(e) state-machines.md names the real retry values (and not DVC); each value is what the source says.
(f) The four package docstrings no longer say 'Skeleton only' / 'DVC pipelines'.
(g) The glossary sentence of concept.chart_budget_meter says that a large hold is not read as
    "within the limit" (Japanese and English), as Meter.tsx counts used + held.

Each checker is a small pure function, and the self-checks at the end feed it a doctored input
(the old text), so that no check is vacuous. Nothing here uses the network or starts a process.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs"
SRC = ROOT / "src/mlops_factory"
README = ROOT / "README.md"
MLOPS = ROOT / "MLOPS_FACTORY.md"
ARCH = ROOT / "ARCHITECTURE.md"
GETTING = DOC / "user/guides/getting-started.md"
WALKTHROUGH = DOC / "user/runbooks/acceptance-walkthrough.md"
CASES_README = DOC / "user/guides/cases/README.md"
ADVANCED = DOC / "user/guides/advanced.md"
CONSOLE = DOC / "user/guides/console.md"
STATE_MACHINES = DOC / "dev/plan/state-machines.md"
RESULTS = DOC / "dev/report/m9-results.md"
DESIGN17 = DOC / "design/17-management-console.md"
GLOSSARY_JA = ROOT / "console/src/glossary/entries/concepts.json"
GLOSSARY_EN = ROOT / "console/src/glossary/entries/en/concepts.json"
METER = ROOT / "console/src/charts/Meter.tsx"
USER_DOCS = [README, MLOPS, *sorted((DOC / "user").rglob("*.md"))]


def text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


def _load_sibling(name: str) -> Any:
    """Load a sibling test module by path (the suite runs in importlib mode)."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "tests/unit" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# --- (a) the re-freeze mark ---

REFREEZE_TEXT = "実機では再固定を確かめていません"
# the line that states the re-freeze fact in each document: a phrase that is on that line only
REFREEZE_LINES: dict[Path, str] = {
    WALKTHROUGH: "同じ内容なら同じ digest になります",
    CASES_README: "同じ内容なら同じ digest になります",
    GETTING: "同じ内容をもう一度固定すると、同じ digest になり",
    MLOPS: "同じ内容をもう一度固定すると同じ digest になる",
}


def refreeze_problems(body: str, name: str, anchor: str, need_triangle: bool = True) -> list[str]:
    """The line that says that freezing the same content again gives the same digest says that it was not
    confirmed on a real machine, and carries no ◎ or ○ (no record of a real re-freeze exists)."""
    lines = [(no, line) for no, line in enumerate(body.splitlines(), 1) if anchor in line]
    if not lines:
        return [f"{name}: no line says {anchor!r}"]
    out = []
    for no, line in lines:
        if REFREEZE_TEXT not in line:
            out.append(f"{name}:{no}: does not say {REFREEZE_TEXT!r}")
        for mark in "◎○":
            if mark in line:
                out.append(f"{name}:{no}: the re-freeze statement carries {mark}")
        if need_triangle and "△" not in line:
            out.append(f"{name}:{no}: the re-freeze statement carries no △")
    return out


def refreeze_anywhere_problems(body: str, name: str) -> list[str]:
    """Any line of a user document that speaks of 再固定を確かめ is not marked ◎ or ○."""
    return [
        f"{name}:{no}: 再固定を確かめ... carries ◎ or ○"
        for no, line in enumerate(body.splitlines(), 1)
        if "再固定を確かめ" in line and ("◎" in line or "○" in line)
    ]


@pytest.mark.parametrize("path", sorted(REFREEZE_LINES, key=str), ids=rel)
def test_the_same_digest_on_refreeze_is_not_marked_as_run(path: Path) -> None:
    # the two procedure documents use the mark; the other two say it in words ("記述です / 記述")
    need_triangle = path in (WALKTHROUGH, CASES_README)
    assert refreeze_problems(text(path), rel(path), REFREEZE_LINES[path], need_triangle) == []
    if not need_triangle:  # said in words: it is a description (記述), not a record
        line = next(x for x in text(path).splitlines() if REFREEZE_LINES[path] in x)
        assert "記述" in line


@pytest.mark.parametrize("path", USER_DOCS, ids=rel)
def test_no_user_document_marks_the_refreeze_as_run(path: Path) -> None:
    assert refreeze_anywhere_problems(text(path), rel(path)) == []


def test_the_refreeze_mechanism_does_have_a_repository_test() -> None:
    """The documents say that the mechanism is checked by a test of the repository: a re-freeze of the same
    content returns the same digest with created False (so the sentence stays true)."""
    body = text(ROOT / "tests/scenarios/test_candidate_integrity.py")
    assert re.search(
        r"\(again\.digest, again\.object_digest, again\.created\)"
        r"\s*==\s*\(fc\.digest, fc\.object_digest, False\)",
        body,
    )
    assert "仕組みの検査はリポジトリのテストにあります" in text(WALKTHROUGH)
    assert "仕組みの検査はリポジトリのテストにあります" in text(CASES_README)


# --- (b) the mark definition ---

# a development reference in a line: a folder or file of the development side, an ADR number, or a link to one
DEV_REFERENCE = re.compile(
    r"docs/dev|(?:^|[^A-Za-z0-9_])dev/|tasks/|tests/|src/|\.claude/|\bADR\b|ADR-?\d{4}"
    r"|CLAUDE\.md|DEVELOPMENT\.md|AUDIT\.md|ARCHITECTURE\.md|開発者向け"
)
DEFINITION_PREFIXES = ("| ◎ 実行 |", "| ○ 記録 |", "| △ 記述 |")


def definition_rows(body: str) -> list[str]:
    return [line for line in body.splitlines() if line.startswith(DEFINITION_PREFIXES)]


def definition_problems(body: str, name: str) -> list[str]:
    """The three definition rows exist and the ◎ and ○ rows (and the △ one) name no development document."""
    rows = definition_rows(body)
    out = [] if len(rows) == 3 else [f"{name}: expected 3 definition rows, found {len(rows)}"]
    for row in rows:
        found = DEV_REFERENCE.findall(row)
        if found:
            out.append(f"{name}: the definition row {row[:12]!r} names a development document: {found}")
        if re.search(r"\]\([^)]*\)", row):
            out.append(f"{name}: the definition row {row[:12]!r} contains a link")
    return out


def cells(row: str) -> list[str]:
    return [c.strip() for c in row.strip().strip("|").split("|")]


def mark_table_problems(body: str, name: str, readme_body: str) -> list[str]:
    """The ◎ / ○ / △ rows of a mark table (first cell: the bare mark) say what the README definition says.

    The ◎ meaning is the same sentence; the ○ and △ meanings contain every sentence of the README meaning."""
    readme_meaning = {row.split("|")[1].strip()[0]: cells(row)[1] for row in definition_rows(readme_body)}
    table = {}
    for line in body.splitlines():
        cs = cells(line) if line.startswith("|") else []
        if len(cs) >= 2 and cs[0] in ("◎", "○", "△"):
            table.setdefault(cs[0], cs[1])
    out = []
    for mark in "◎○△":
        if mark not in table:
            out.append(f"{name}: no {mark} row in the mark table")
            continue
        for sentence in [s for s in re.split(r"。", readme_meaning[mark]) if s]:
            if sentence not in table[mark]:
                out.append(f"{name}: the {mark} row does not say the README's {sentence!r}")
    if "◎" in table and table["◎"] != readme_meaning["◎"]:
        out.append(f"{name}: the ◎ row is not the README's ◎ meaning")
    return out


def test_the_readme_definition_rows_have_no_development_reference() -> None:
    assert definition_problems(text(README), "README.md") == []


def test_the_k08_test_has_no_exemption_and_covers_mlops_factory() -> None:
    k08 = _load_sibling("test_k08_m10_docs")
    assert not hasattr(k08, "EXEMPT_DEV_LINES")
    assert MLOPS in k08.CHECKED and README in k08.CHECKED
    # the rows pinned verbatim by K08 are the rows of the README (and carry no reference, hence no exemption)
    assert k08.pinned_problems(text(README), k08.MARK_DEFINITION, "README.md") == []
    assert definition_problems(k08.MARK_DEFINITION, "K08 MARK_DEFINITION") == []
    # ARCHITECTURE.md is a development document for the rule
    assert k08.DEV_MENTION.search("[ARCHITECTURE.md](ARCHITECTURE.md)")
    assert k08.dev_ref_problems("詳しくは ARCHITECTURE.md を見る。", "x")
    assert k08.dev_ref_problems(k08.text(MLOPS), "MLOPS_FACTORY.md") == []


@pytest.mark.parametrize("path", [CASES_README, ADVANCED], ids=rel)
def test_the_mark_tables_say_what_the_readme_definition_says(path: Path) -> None:
    assert mark_table_problems(text(path), rel(path), text(README)) == []


# --- (c) the dev tag ---

TAG_OPEN = "（開発者向け"
# a limitation, a warning or a statement of what was not run: these belong before the tag, not inside it
LIMITATION_WORDS = re.compile(
    r"未確認|未実行|未実施|限界|できません|実行していない|記録は無い|記録が無い|ありません|受け入れた|注意"
)


def tag_spans(line: str) -> list[tuple[int, str]]:
    """Every （開発者向け…） of a line: its start and its text (full-width parentheses may nest)."""
    spans = []
    i = 0
    while True:
        i = line.find(TAG_OPEN, i)
        if i < 0:
            return spans
        depth, j = 0, i
        while j < len(line):
            if line[j] == "（":
                depth += 1
            elif line[j] == "）":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        spans.append((i, line[i : j + 1]))
        i = j + 1


def dev_tag_wrap_problems(body: str, name: str) -> list[str]:
    """The tag `（開発者向け：…）` wraps a development reference and nothing else.

    It names one, it has no limitation inside it, and in a table row the text before it (the limitation or
    the fact) is not empty."""
    out = []
    for no, line in enumerate(body.splitlines(), 1):
        for start, span in tag_spans(line):
            if not span.startswith(TAG_OPEN + "："):
                continue  # the bare label and （開発者向け。…） are checked by K08 at line level
            if not DEV_REFERENCE.search(span[len(TAG_OPEN) :]):
                out.append(f"{name}:{no}: the tag wraps no development reference: {span[:60]}")
            limitation = LIMITATION_WORDS.search(span)
            if limitation:
                out.append(
                    f"{name}:{no}: a limitation ({limitation.group(0)}) is inside the tag: {span[:60]}"
                )
            if line.startswith("|") and not line[:start].strip(" |"):
                out.append(f"{name}:{no}: the table row has nothing before the tag")
    return out


@pytest.mark.parametrize("path", USER_DOCS, ids=rel)
def test_a_dev_tag_wraps_only_a_development_reference_and_follows_the_limitation(path: Path) -> None:
    assert dev_tag_wrap_problems(text(path), rel(path)) == []


def _row(body: str, key: str) -> str:
    rows = [line for line in body.splitlines() if line.startswith("|") and key in line]
    assert len(rows) == 1, (key, rows)
    return rows[0]


def test_the_limitation_comes_before_the_tag_in_the_readme_rows_that_were_fixed() -> None:
    body = text(README)
    run = _row(body, "`uv run factory pipeline run --case <case>`（`--retry-failed`")
    assert run.index("実データは未実行") < run.index(TAG_OPEN)
    report = _row(body, "`uv run factory tune report --request <id> [--reproduce]`")
    assert report.index("CLI で終了 0 になる実行の記録は無い") < report.index(TAG_OPEN)
    assert report.index("終了 2 は実機で確認") < report.index(TAG_OPEN)
    for row in (run, report):
        before, tag = row[: row.index(TAG_OPEN)], row[row.index(TAG_OPEN) :]
        assert before.strip(" |")
        assert DEV_REFERENCE.search(tag[len(TAG_OPEN) :])
        assert not LIMITATION_WORDS.search(tag)


def test_the_readme_rows_with_a_tag_have_text_before_it_and_a_reference_in_it() -> None:
    rows = [line for line in text(README).splitlines() if line.startswith("|") and TAG_OPEN + "：" in line]
    assert len(rows) >= 3
    for row in rows:
        start = row.index(TAG_OPEN + "：")
        assert row[:start].strip(" |"), row[:40]
        assert DEV_REFERENCE.search(row[start + len(TAG_OPEN) :]), row[:40]


def test_the_console_guide_and_advanced_limitations_stand_before_the_tag() -> None:
    console = text(CONSOLE)
    chip = _row(console, "説明チップの開閉")
    assert "実ブラウザの確認は" in chip and chip.index("実ブラウザの確認は") < chip.index(TAG_OPEN)
    y22 = _row(console, "操作の画面（ログインの無い画面")
    assert y22.index("確認できません") < y22.index(TAG_OPEN)
    advanced = next(line for line in text(ADVANCED).splitlines() if line.startswith("| ○ |"))
    assert advanced.index("リポジトリのテストでは再実行していない") < advanced.index(TAG_OPEN)


# --- (d) console.md ---

CHIP_ROW_KEY = "| 説明チップの開閉（Enter・Space・Esc）と、hover に頼らないこと"
Y22_ROW_KEY = "| 操作の画面（ログインの無い画面、警告の帯、確認の段）の描画"
OLD_CHIP_WORDS = re.compile(
    r"一時的|一時の|temporary|リポジトリの e2e には含めていない|含めていない|○（実ブラウザ）"
)


def chip_row_problems(row: str) -> list[str]:
    """The chip row is ◎, cites the repository e2e (m9.spec.ts test (1)) and Y23, and is not "temporary"."""
    out = []
    marks = cells(row)[1]
    if marks != "◎":
        out.append(f"the mark cell is {marks!r}, not ◎")
    for needed in ("console/e2e/m9.spec.ts", "(1)", "Y23"):
        if needed not in row.replace("の (1)", " (1)").replace("の(1)", " (1)"):
            out.append(f"the row does not cite {needed!r}")
    found = OLD_CHIP_WORDS.search(row)
    if found:
        out.append(f"the row still says {found.group(0)!r}")
    return out


def reverification_problems(body: str, name: str) -> list[str]:
    """A sentence that links Y22, a re-verification and the Operations.tsx wording fix says that it cannot be
    confirmed; no sentence claims it. (Sentences are split at 。 outside full-width parentheses.)"""
    out = []
    for no, line in enumerate(body.splitlines(), 1):
        for sentence in re.split(r"。(?![^（]*）)", line):
            if (
                "Y22" in sentence
                and "再検証" in sentence
                and re.search(r"Operations\.tsx|読取り専用時の文言", sentence)
                and not re.search(r"確認でき(?:ません|ない)|主張しない", sentence)
            ):
                out.append(f"{name}:{no}: claims the Y22 re-verification after the fix: {sentence[:70]}")
    return out


def test_the_chip_row_of_the_console_guide_is_the_repository_e2e() -> None:
    assert chip_row_problems(_row(text(CONSOLE), CHIP_ROW_KEY)) == []
    assert OLD_CHIP_WORDS.search(text(CONSOLE)) is None


def test_the_y22_row_says_that_the_reverification_cannot_be_confirmed() -> None:
    row = _row(text(CONSOLE), Y22_ROW_KEY)
    assert "Y22" in row and "確認できません" in row
    assert "再検証し、done" not in row and "done になった" not in row


@pytest.mark.parametrize("path", [CONSOLE, RESULTS, DESIGN17], ids=rel)
def test_no_document_claims_a_y22_reverification_after_the_operations_fix(path: Path) -> None:
    body = text(path)
    assert reverification_problems(body, rel(path)) == []
    # the check is not vacuous here: the document does speak of the Y22 re-verification and the fix
    assert any(
        "Y22" in s and "再検証" in s and re.search(r"Operations\.tsx|読取り専用時の文言", s)
        for line in body.splitlines()
        for s in re.split(r"。(?![^（]*）)", line)
    )


def _ended_at(task: str) -> datetime:
    value = json.loads(text(ROOT / f"tasks/evidence/{task}.json"))["ended_at"]
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def test_the_evidence_supports_the_cannot_confirm_statement() -> None:
    """The documents say that the order "Y22 re-verified after the Operations.tsx fix" cannot be confirmed
    from the evidence, because Y22's evidence is older than Y23's and the two code digests differ.

    This fails only when that statement becomes false: Y22 was verified again after Y23's evidence was
    written (its `ended_at` is no longer earlier than Y23's). A re-verification of Y20 alone, or of Y22
    before Y23, leaves the documents true and does not fail it."""
    digest = {t: json.loads(text(ROOT / f"tasks/evidence/{t}.json"))["code_digest"] for t in ("Y22", "Y23")}
    assert _ended_at("Y22") < _ended_at("Y23")
    assert digest["Y22"] != digest["Y23"]
    for path in (RESULTS, DESIGN17):
        assert re.search(r"code digest(?:が異なり|が異なる)", text(path)), rel(path)
    assert "同じcode digest" in text(RESULTS)


# --- (d2) the corrected statements of the architecture and the ADR ---


def _architecture_retry_section() -> str:
    body = text(ARCH)
    start = body.index("### 5.5 再試行の規則")
    end = body.index("\n## ", start)
    return body[start:end]


def test_the_architecture_retry_section_does_not_say_that_the_retry_is_unified() -> None:
    section = _architecture_retry_section()
    assert "一本化" not in section
    for line in text(ARCH).splitlines():
        assert not ("一本化" in line and re.search(r"再試行|retry", line, re.I)), line[:80]


def test_the_architecture_retry_section_names_the_attempt_limits() -> None:
    section = _architecture_retry_section()
    assert "最大 3 試行" in section
    assert "既定 4" in section


def test_the_adr_0073_does_not_state_that_y22_was_verified_again_after_the_fix() -> None:
    body = text(ROOT / "docs/dev/adr/0073-console-usability.md")
    assert "確認できない" in body
    assert reverification_problems(body, "ADR-0073") == []


# --- (e) the retry values ---

RETRY_PARAGRAPH_START = "controller 側の実 retry 上限は"


def retry_paragraph(body: str) -> str:
    return next((p for p in body.split("\n\n") if p.startswith(RETRY_PARAGRAPH_START)), "")


def retry_problems(body: str) -> list[str]:
    paragraph = retry_paragraph(body)
    if not paragraph:
        return [f"no paragraph starts with {RETRY_PARAGRAPH_START!r}"]
    out = []
    if re.search(r"DVC", paragraph, re.I):
        out.append("the retry paragraph names DVC (retired in J04)")
    for needed in ("最大2回", "maximum_attempts=1", "最大3試行", "既定4試行"):
        if needed not in paragraph:
            out.append(f"the retry paragraph does not say {needed!r}")
    for needed in ("schema 違反", "policy deny", "統計的な不合格"):
        if needed not in paragraph:
            out.append(f"the retry paragraph does not say that {needed!r} is not retried")
    return out


def test_the_retry_paragraph_names_the_real_values_and_not_dvc() -> None:
    assert retry_problems(text(STATE_MACHINES)) == []


def test_the_retry_values_are_what_the_source_says() -> None:
    from mlops_factory.batch.workflow import READ_RETRY
    from mlops_factory.loops.experiment.controller import ExperimentConfig
    from mlops_factory.loops.factory.controller import MAX_RUN_RETRIES
    from mlops_factory.orchestration.activities import STAGE_RETRY_POLICY
    from mlops_factory.orchestration.inference import SETTLE_RETRY, InferenceJobRequest, InferenceSettings
    from mlops_factory.orchestration.workflows import SHORT_RETRY

    paragraph = retry_paragraph(text(STATE_MACHINES))
    # controller level: at most 2 (transient faults)
    assert MAX_RUN_RETRIES == 2 and ExperimentConfig(case="c", request="r").transient_retries == 2
    assert "最大2回" in paragraph
    # the training stage is never retried by Temporal
    assert STAGE_RETRY_POLICY.maximum_attempts == 1
    assert "maximum_attempts=1" in paragraph
    # idempotent ledger writes and reads: at most 3 attempts, in the three workflows
    assert {SHORT_RETRY.maximum_attempts, SETTLE_RETRY.maximum_attempts, READ_RETRY.maximum_attempts} == {3}
    assert "最大3試行" in paragraph
    # the asynchronous inference run: 4 attempts by default (request and settings agree)
    assert InferenceJobRequest.model_fields["attempts"].default == 4
    assert InferenceSettings().attempts == 4
    assert "既定4試行" in paragraph


def test_the_orchestration_constants_are_where_the_paragraph_places_them() -> None:
    """The paragraph speaks of ledger writes and reads and of the run of the inference job.

    Those constants exist in the source with the stated numbers (read from the source text, not imported)."""
    workflows = text(SRC / "orchestration/workflows.py")
    inference = text(SRC / "orchestration/inference.py")
    batch = text(SRC / "batch/workflow.py")
    activities = text(SRC / "orchestration/activities.py")
    assert re.search(r"^SHORT_RETRY = RetryPolicy\(maximum_attempts=3\b", workflows, re.M)
    assert re.search(r"^SETTLE_RETRY = RetryPolicy\(maximum_attempts=3\b", inference, re.M)
    assert re.search(r"^READ_RETRY = RetryPolicy\(maximum_attempts=3\b", batch, re.M)
    assert re.search(r"^STAGE_RETRY_POLICY = RetryPolicy\(maximum_attempts=1\)", activities, re.M)
    assert re.search(r"attempts: Annotated\[int, Field\(ge=1, le=10\)\] = 4", inference)
    assert re.search(r"maximum_attempts=req\.attempts", inference)


# --- (f) the docstrings ---

DOCSTRING_PACKAGES = ("orchestration", "console", "backends", "pipelines")


def docstring_problems(body: str, name: str) -> list[str]:
    out = []
    if "Skeleton only" in body:
        out.append(f"{name}: still says 'Skeleton only'")
    if name.startswith("pipelines") and re.search(r"DVC pipelines", body):
        out.append(f"{name}: still claims 'DVC pipelines'")
    if not body.lstrip().startswith('"""'):
        out.append(f"{name}: has no docstring")
    return out


@pytest.mark.parametrize("package", DOCSTRING_PACKAGES)
def test_the_package_docstring_is_no_longer_a_skeleton(package: str) -> None:
    body = text(SRC / package / "__init__.py")
    assert docstring_problems(body, f"{package}/__init__.py") == []
    assert len(body.strip()) > 40  # a real description, not an empty module


def test_the_pipelines_docstring_says_that_dvc_is_retired() -> None:
    body = text(SRC / "pipelines/__init__.py")
    assert "DVC is retired" in body and "Temporal" in body


def test_the_architecture_limitation_names_only_the_files_that_are_still_stale() -> None:
    body = text(ARCH)
    line = next(x for x in body.splitlines() if x.startswith("- **文書と冒頭の説明の食い違い。**"))
    assert "src/mlops_factory/pipelines/stage.py" in line and "src/mlops_factory/cases/" in line
    for package in ("orchestration", "console", "backends"):
        assert f"{package}/__init__.py" not in line
    assert "Skeleton only" not in body
    # the limitation is true: those files still mention the retired DVC (else it is out of date)
    assert "DVC" in text(SRC / "pipelines/stage.py")
    assert any("DVC" in text(p) for p in (SRC / "cases").rglob("*.py"))


# --- (g) the glossary ---

KEY = "concept.chart_budget_meter"
JA_NEW = "確定が枠に収まっていても、保留が多ければ「枠内」とは読まない。"
JA_OLD = "枠が使い切られていても"
EN_NEW = (
    'Even when the committed amount fits inside the limit, a large hold is not read as "within the limit".'
)


def meter_reading_problems(reading: str, new: str, old_fragments: tuple[str, ...], name: str) -> list[str]:
    out = [] if new in reading else [f"{name}: the reading does not say {new!r}"]
    out += [f"{name}: the reading still says {frag!r}" for frag in old_fragments if frag in reading]
    return out


def test_the_budget_meter_reading_says_that_a_large_hold_is_not_within_the_limit() -> None:
    ja = json.loads(text(GLOSSARY_JA))[KEY]["reading"]
    en = json.loads(text(GLOSSARY_EN))[KEY]["reading"]
    assert meter_reading_problems(ja, JA_NEW, (JA_OLD, "使い切"), "ja") == []
    assert meter_reading_problems(en, EN_NEW, ("used up", "is used up", "spent"), "en") == []


def test_the_budget_meter_reading_agrees_with_the_meter() -> None:
    """The sentence is true because the meter counts committed + held against the limit (Meter.tsx).

    So a limit spent by holds is not "within the limit"."""
    source = text(METER)
    assert "`used + held` against the limit" in source
    assert "holding" in source and "held.amount" in source
    ja = json.loads(text(GLOSSARY_JA))[KEY]["reading"]
    assert "committed + held" in ja and "limit - committed - held" in ja


# --- self-checks (doctored) ---

OLD_REFREEZE = "同じ内容なら同じ digest になります（○：実機で確かめました）。"
OLD_DEFINITION = (
    "| 印 | 意味 | 根拠の書き方 |\n|---|---|---|\n"
    "| ◎ 実行 | 記録された evidence（`tasks/evidence/`）が実行した | 根拠を併記する |\n"
    "| ○ 記録 | 実機確認に記載がある | 記録の名前（例：[記録](docs/dev/report/x.md) C1）を併記する |\n"
    "| △ 記述 | 記述だけ | 理由を書く |\n"
)
NEW_DEFINITION = text(README)


def test_selfcheck_the_refreeze_checker_fails_on_the_old_mark() -> None:
    anchor = "同じ内容なら同じ digest になります"
    good = f"{anchor}（△：{REFREEZE_TEXT}。仕組みの検査はリポジトリのテストにあります）。"
    assert refreeze_problems(good, "x", anchor) == []
    assert refreeze_problems(OLD_REFREEZE, "x", anchor)  # ○ and no statement that it was not confirmed
    assert refreeze_problems(good.replace("△", "○"), "x", anchor)
    assert refreeze_problems(good.replace("△", "◎"), "x", anchor)
    assert refreeze_problems(good.replace("△：", ""), "x", anchor)  # no △
    assert refreeze_problems(good.replace(REFREEZE_TEXT, "確かめました"), "x", anchor)
    assert refreeze_problems("別の文。", "x", anchor)  # the statement is gone
    assert refreeze_anywhere_problems("○：再固定を確かめました。", "x")
    assert refreeze_anywhere_problems("◎ 再固定を確かめた", "x")
    assert refreeze_anywhere_problems(good, "x") == []


def test_selfcheck_the_definition_checker_fails_on_the_old_rows() -> None:
    assert definition_problems(NEW_DEFINITION, "README") == []
    old = definition_problems(OLD_DEFINITION, "x")
    assert any("◎ 実行" in p for p in old) and any("○ 記録" in p for p in old)
    assert any("contains a link" in p for p in old)
    assert definition_problems("本文だけ。", "x")  # the rows are missing
    for reference in ("tasks/evidence/A.json", "docs/dev/x.md", "ADR-0073", "CLAUDE.md", "(開発者向け)"):
        doctored = NEW_DEFINITION.replace(
            "根拠のテストや記録を併記する", f"根拠のテストや記録（{reference}）を併記する", 1
        )
        assert definition_problems(doctored, "x"), reference


def test_selfcheck_the_mark_table_checker_fails_on_the_old_wording() -> None:
    table = text(CASES_README)
    assert mark_table_problems(table, "x", NEW_DEFINITION) == []
    old = table.replace("記録された検査の結果が", "記録された evidence が")
    assert old != table and mark_table_problems(old, "x", NEW_DEFINITION)
    old = table.replace("そのコマンドを実際に実行した記載がある", "実行した結果が残っている")
    assert old != table and mark_table_problems(old, "x", NEW_DEFINITION)
    assert mark_table_problems("| ◎ | x |\n", "x", NEW_DEFINITION)


def test_selfcheck_the_tag_checker_fails_on_a_limitation_inside_the_tag() -> None:
    fine = (
        "| ○ fixture で実行。実データは未実行（開発者向け：[記録](docs/dev/report/m7-usage-check.md) C1） |"
    )
    assert dev_tag_wrap_problems(fine, "x") == []
    inside = "| ○ fixture で実行（開発者向け：実データは未実行。[記録](docs/dev/report/m7-usage-check.md)） |"
    assert any("limitation" in p for p in dev_tag_wrap_problems(inside, "x"))
    only_limitation = "| ○ 実行（開発者向け：実データは未実行です） |"
    problems = dev_tag_wrap_problems(only_limitation, "x")
    assert any("no development reference" in p for p in problems)
    nothing_before = "| （開発者向け：`tests/unit/test_x.py`） | 本文 |"
    assert any("nothing before the tag" in p for p in dev_tag_wrap_problems(nothing_before, "x"))
    assert dev_tag_wrap_problems("`x` ◎（開発者向け）", "x") == []  # the bare label
    assert dev_tag_wrap_problems("（開発者向け：構成は [ARCHITECTURE.md](ARCHITECTURE.md)。）", "x") == []
    nested = "限界です（開発者向け：`tasks/A.yaml`（注意あり））"
    assert dev_tag_wrap_problems(nested, "x")  # the nested parentheses are inside the tag


def test_selfcheck_the_tag_span_parser_balances_the_parentheses() -> None:
    line = "a（開発者向け：x（y）z）b（開発者向け）"
    assert [s for _, s in tag_spans(line)] == ["（開発者向け：x（y）z）", "（開発者向け）"]
    assert tag_spans("no tag") == []


def test_selfcheck_the_chip_row_checker_fails_on_the_old_row() -> None:
    row = _row(text(CONSOLE), CHIP_ROW_KEY)
    assert chip_row_problems(row) == []
    old = (
        "| 説明チップの開閉（Enter・Space・Esc）と、hover に頼らないこと | "
        "◎（単体・統合）、○（実ブラウザ） | "
        "Y13 の verify。"
        "実ブラウザの確認は、検査のための一時的な spec による記録（リポジトリの e2e には含めていない） |"
    )
    problems = chip_row_problems(old)
    assert any("not ◎" in p for p in problems) and any("still says" in p for p in problems)
    assert any("m9.spec.ts" in p for p in problems)
    assert chip_row_problems(row.replace("| ◎ |", "| ○ |"))
    assert chip_row_problems(row.replace("Y23", "Y13"))
    assert chip_row_problems(row.replace("console/e2e/m9.spec.ts", "x.spec.ts"))


def test_selfcheck_the_reverification_checker_fails_on_the_old_claim() -> None:
    old = (
        "Y23 の審査で `Operations.tsx` の読取り専用時の文言を直した後、"
        "`factory task sweep` で Y22 を再検証し、"
        "done になった（2026-11-27）"
    )
    assert reverification_problems(old, "x")
    new = _row(text(CONSOLE), Y22_ROW_KEY)
    assert reverification_problems(new, "x") == []
    assert reverification_problems("Operations.tsx を直した後に Y22 を再検証した。", "x")
    assert reverification_problems("Y22 を再検証した。", "x") == []  # no link to the fix: not this claim
    assert reverification_problems("Operations.tsx の修正の後の Y22 の再検証は、確認できません。", "x") == []


def test_selfcheck_the_retry_checker_fails_on_a_wrong_paragraph() -> None:
    body = text(STATE_MACHINES)
    assert retry_problems(body) == []
    paragraph = retry_paragraph(body)
    assert paragraph
    for old, new, expect in (
        ("最大2回", "最大3回", "最大2回"),
        ("maximum_attempts=1", "maximum_attempts=3", "maximum_attempts=1"),
        ("最大3試行", "最大5試行", "最大3試行"),
        ("既定4試行", "既定2試行", "既定4試行"),
        ("policy deny", "policy 違反", "policy deny"),
    ):
        assert old in paragraph, old
        problems = retry_problems(body.replace(paragraph, paragraph.replace(old, new)))
        assert any(expect in p for p in problems), (old, problems)
    assert any(
        "DVC" in p
        for p in retry_problems(body.replace(paragraph, paragraph + "DVC の stage は retry する。"))
    )
    assert any("no paragraph" in p for p in retry_problems("# t\n\n本文\n"))


def test_selfcheck_the_docstring_checker_fails_on_the_old_docstrings() -> None:
    assert docstring_problems('"""Skeleton only."""', "orchestration/__init__.py")
    assert docstring_problems('"""DVC pipelines and the runner."""', "pipelines/__init__.py")
    assert docstring_problems("import os", "x/__init__.py")
    assert (
        docstring_problems('"""Case pipelines on Temporal (DVC is retired)."""', "pipelines/__init__.py")
        == []
    )


def test_selfcheck_the_glossary_checker_fails_on_the_old_sentence() -> None:
    ja = json.loads(text(GLOSSARY_JA))[KEY]["reading"]
    en = json.loads(text(GLOSSARY_EN))[KEY]["reading"]
    assert meter_reading_problems(ja, JA_NEW, (JA_OLD,), "ja") == []
    old_ja = ja.replace(JA_NEW, "枠が使い切られていても、保留が多ければ「枠内」とは読まない。")
    assert old_ja != ja and meter_reading_problems(old_ja, JA_NEW, (JA_OLD,), "ja")
    old_en = en.replace(
        EN_NEW, 'Even when the limit is used up, a large hold is not read as "within the limit".'
    )
    assert old_en != en and meter_reading_problems(old_en, EN_NEW, ("used up",), "en")
    assert meter_reading_problems("", JA_NEW, (JA_OLD,), "ja")
