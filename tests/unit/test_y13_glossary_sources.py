"""Y13-S3: the glossary of the console rests on the design documents, and describes without deciding.

The glossary (`console/src/glossary/entries/*.json`) is the one place with the explanations the chips
show (ADR-0073 decision 1). Here it is checked as data, with no Node needed:

* every entry has a name (`term`), a meaning (`meaning`), a way of reading it (`reading`), a caution
  (`caution`) and a source; the keys are unique across the files and under a known namespace; an
  operation has its four facts and nothing else has them;
* every source names a design document of `docs/design/` and a heading that is in it (the heading of the
  document itself when it has no sections); a `quote`, when given, is in that document;
* no entry says what the system does not do. A forbidden phrase is checked (a promise of a safe,
  automatic or guaranteed outcome, a decision such as "pass", "should deploy", a cause), the
  capabilities that the design documents say are NOT implemented are named only with a negation or a
  pointer to where they are done, and nothing reads the open operations as safe, protected or approved.

Every checker is a function over text and is run on bad text too, so a check that finds nothing is not a
blind one.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, get_args

import pytest

ROOT = Path(__file__).resolve().parents[2]
ENTRIES = ROOT / "console" / "src" / "glossary" / "entries"
DESIGN = ROOT / "docs" / "design"
NAMESPACES = (
    "screen",
    "concept",
    "control",
    "field",
    "operation",
    "dimension",
    "metric",
    "section",
    "family",
    "reason",
    "state",
    "word",
)
TEXT_FIELDS = ("meaning", "reading", "caution")
OPERATION_FACTS = ("happens", "who", "undo", "audit")
JAPANESE = re.compile(r"[぀-ヿ一-鿿]")


# ----------------------------------------------------------------------------- loading


def load_files() -> dict[str, dict[str, Any]]:
    """Every entries file; a duplicate key inside a file is refused (json keeps the last one silently)."""

    def no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        keys = [k for k, _ in pairs]
        dup = [k for k, n in Counter(keys).items() if n > 1]
        assert not dup, f"duplicate keys in one file: {dup}"
        return dict(pairs)

    files = sorted(ENTRIES.glob("*.json"))
    assert files, f"no glossary file in {ENTRIES}"
    return {p.name: json.loads(p.read_text(encoding="utf-8"), object_pairs_hook=no_duplicates) for p in files}


def glossary() -> dict[str, dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    for name, entries in load_files().items():
        for key, entry in entries.items():
            assert key not in merged, f"{key} is in {name} and in another glossary file"
            merged[key] = entry
    return merged


# ----------------------------------------------------------------- headings of the design documents


def normalise(heading: str) -> str:
    """A heading as its readers see it: a link is its text, the spaces are single."""
    return " ".join(re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", heading).split())


def parse_sections(text: str) -> list[tuple[int, str, str]]:
    """(level, normalised heading, text of the section) for every heading, code blocks skipped.

    A section runs from its heading to the next heading of the same or a higher level. The text of a level-1
    heading that has sections below it is only what comes BEFORE the first of them (its preamble):
    the sections
    are cited by their own headings, and a quote must stand inside the section it is cited with.
    """
    lines = text.splitlines()
    marks: list[tuple[int, int, str]] = []  # (line, level, heading)
    in_code = False
    for n, line in enumerate(lines):
        if line.startswith("```"):
            in_code = not in_code
            continue
        match = None if in_code else re.match(r"^(#{1,6})\s+(.*?)\s*#*\s*$", line)
        if match:
            marks.append((n, len(match.group(1)), normalise(match.group(2))))
    out: list[tuple[int, str, str]] = []
    for k, (n, level, heading) in enumerate(marks):
        end = len(lines)
        for n2, level2, _ in marks[k + 1 :]:
            if level2 <= level or level == 1:
                end = n2
                break
        out.append((level, heading, "\n".join(lines[n + 1 : end])))
    return out


def headings(doc: Path) -> list[str]:
    return [heading for _, heading, _ in parse_sections(doc.read_text(encoding="utf-8"))]


def ref_problems(ref: Any, docs_root: Path, *, kind: str, allowed: str) -> list[str]:
    """Why a {doc, heading[, quote]} is not a real heading of a real document, or its quote is not
    in that section."""
    if (
        not isinstance(ref, dict)
        or not {"doc", "heading"} <= set(ref)
        or set(ref) - {"doc", "heading", "quote", "adr"}
    ):
        return [f"the {kind} is not {{doc, heading[, quote]}}: {ref!r}"]
    doc, heading = ref.get("doc"), ref.get("heading")
    if not isinstance(doc, str) or not re.fullmatch(allowed, doc):
        return [f"not a {kind} document: {doc!r}"]
    path = docs_root / doc
    if not path.is_file():
        return [f"{doc} does not exist"]
    sections = parse_sections(path.read_text(encoding="utf-8"))
    found = [text for _, name, text in sections if isinstance(heading, str) and name == normalise(heading)]
    if not found:
        return [f"{doc} has no heading {heading!r}"]
    quote = ref.get("quote")
    if quote is not None and (not isinstance(quote, str) or quote not in found[0]):
        where = "elsewhere in the document" if quote in path.read_text(encoding="utf-8") else "nowhere in it"
        return [f"{doc}: the quote {quote!r} is not inside the section {heading!r} ({where})"]
    return []


DESIGN_DOC = r"docs/design/\d\d-[a-z-]+\.md"
ADR_DOC = r"docs/dev/adr/\d{4}-[a-z0-9-]+\.md"


def source_problems(entry: dict[str, Any], docs_root: Path = ROOT) -> list[str]:
    """Why the source of one entry is not a real design-document section (empty: it is).

    An ADR may be cited BESIDES the design document (`source.adr`), only to give the current
    decision where the
    design document is known to be stale; the design document is always cited too.
    """
    source = entry.get("source")
    if not isinstance(source, dict):
        return [f"the source is not {{doc, heading[, quote]}}: {source!r}"]
    design = {k: v for k, v in source.items() if k != "adr"}
    out = ref_problems(design, docs_root, kind="design", allowed=DESIGN_DOC)
    if "adr" in source:
        out += ref_problems(source["adr"], docs_root, kind="ADR", allowed=ADR_DOC)
    return out


# ----------------------------------------------------------------------------- what an entry must not say

# a promise, a decision or a cause (the description describes: docs/design/13-explainability.md).
# The STRICT ones are refused wherever they stand; the CONDITIONAL ones (advice, a cause, a
# recommendation) are refused unless the sentence denies them ("... is not a decision to deploy"),
# because a description may say what a word does not mean.
STRICT_PHRASES: tuple[tuple[str, str], ...] = (
    (
        r"自動(?:で|的に)?(?:再学習|昇格|配備|retrain|promote)",
        "an automatic retraining, promotion or deployment",
    ),
    (r"保証", "a guarantee"),
    (r"安全|安心|セキュア", "safe or secure"),
    (r"本番", "a production claim"),
    (r"必ず|確実に|絶対(?:に|的)", "an absolute"),
    (r"合格|不合格", "a pass or fail verdict in words (the verdict words pass and fail are only named)"),
    (
        r"\b(?:safe|safely|secure|secured|protected|trusted|guarded|authori[sz]ed)\b",
        "the words that read the open operations as safe",
    ),
    (
        r"(?i)sign[ -]?in|log[ -]?in|password|\bsession\b|credential|anonymous|authenticated",
        "a login word (there is no login)",
    ),
)
CONDITIONAL_PHRASES: tuple[tuple[str, str], ...] = (
    (r"(?:配備|昇格|採用|承認|再学習|実行)(?:して|する)(?:よい|べき|ください|ほうがよい)", "advice to act"),
    (r"すべき|推奨|お勧め|おすすめ", "a recommendation"),
    (r"(?:が|の)原因(?:です|である|だ)|原因は.{0,30}(?:です|である)", "a cause stated as a fact"),
    (
        r"(?:により|のため|ので)(?:精度|性能|品質)が(?:上がっ|下がっ|向上|低下)",
        "a causal claim about quality",
    ),
)
DENIAL = re.compile(r"ない|ません|無い|ではなく|でも.{0,12}ない")

# what the design documents say is NOT implemented, each with the reason; an entry may name it only
# with a negation or a pointer to where it is done
UNIMPLEMENTED: tuple[tuple[str, str], ...] = (
    (
        r"ラベルの(?:訂正|付与)|second review|ラベルを訂正",
        "17 §4: the console records only hold and reject; labelling is on the :8200 screen",
    ),
    (
        r"(?:コンソール|この画面|ここ)[^。]{0,20}(?:permit|配備許可)[^。]{0,10}(?:発行|失効)",
        "ADR-0073 decision 4: permits are not issued or revoked from the console",
    ),
    (r"Temporal UI.{0,10}(?:埋め込|リンク)", "17 §5: the Temporal UI is not embedded"),
    (r"並列trial|pruner", "15 §7: no parallel trial and no pruner"),
    (r"ONNX.{0,8}既定", "16 §5: ONNX is not the default"),
    (r"serving framework", "16 §5: no serving framework is used"),
    (
        r"(?:コンソール|この画面|ここ)[^。]{0,20}受入評価を(?:実行|行)",
        "ADR-0067: M7 and M9 run no acceptance evaluation",
    ),
    (r"Firefox|WebKit", "17 §7: only chromium was checked"),
    (r"pipeline status|pipeline cancel", "15 §7: `pipeline status` and `cancel` do not exist"),
    (
        r"(?:止め|停止し|取り消し)た(?:job|workflow|仕事|jobやworkflow)を再開(?:する|できる|します)",
        "the console has no operation that restarts a stopped job or workflow",
    ),
)
NEGATION = re.compile(
    r"ない|無い|ません|ではなく|ではない|別|のみ|だけ|CLI|:8200|審査画面|review画面|ありません|行わない|行えない|禁止"
)


def sentences(text: str) -> list[str]:
    return [s for s in re.split(r"[。\n]", text) if s.strip()]


def forbidden_in(text: str) -> list[str]:
    out = [why for pattern, why in STRICT_PHRASES if re.search(pattern, text)]
    for sentence in sentences(text):
        if DENIAL.search(sentence):
            continue
        out += [why for pattern, why in CONDITIONAL_PHRASES if re.search(pattern, sentence)]
    return out


def unimplemented_claims(text: str) -> list[str]:
    """Sentences that name an unimplemented capability without a negation or a pointer to where it is done."""
    out: list[str] = []
    for sentence in sentences(text):
        for pattern, why in UNIMPLEMENTED:
            if re.search(pattern, sentence) and not NEGATION.search(sentence):
                out.append(f"{why}: {sentence!r}")
    return out


def entry_text(entry: dict[str, Any]) -> str:
    parts = [entry["term"], *(entry[f] for f in TEXT_FIELDS)]
    operation = entry.get("operation")
    if operation:
        parts.extend(operation[k] for k in OPERATION_FACTS)
    return "\n".join(parts)


# ----------------------------------------------------------------------------- the entries


def test_the_glossary_is_in_files_and_is_large_enough_to_cover_the_screens() -> None:
    files = load_files()
    assert {"screens.json", "fields.json", "metrics.json", "dimensions.json", "operations.json"} <= set(files)
    assert len(glossary()) > 300


def test_every_entry_has_a_name_a_meaning_a_way_of_reading_a_caution_and_a_source() -> None:
    bad: list[str] = []
    for key, entry in glossary().items():
        expected = {"term", *TEXT_FIELDS, "source"} | (
            {"operation"} if key.startswith("operation.") else set()
        )
        if set(entry) != expected:
            bad.append(f"{key}: the fields are {sorted(entry)}, not {sorted(expected)}")
            continue
        for field in ("term", *TEXT_FIELDS):
            if not isinstance(entry[field], str) or not entry[field].strip():
                bad.append(f"{key}: {field} is empty")
        for field in TEXT_FIELDS:
            if not JAPANESE.search(entry[field]):
                bad.append(f"{key}: {field} is not written in Japanese")
        if key.startswith("operation."):
            facts = entry["operation"]
            if set(facts) != set(OPERATION_FACTS) or not all(
                isinstance(facts[k], str) and len(facts[k]) > 10 for k in OPERATION_FACTS
            ):
                bad.append(f"{key}: an operation needs happens, who, undo and audit")
    assert bad == [], "\n".join(bad)


def test_the_keys_are_unique_across_files_and_under_a_known_namespace() -> None:
    seen: dict[str, str] = {}
    for name, entries in load_files().items():
        for key in entries:
            assert key not in seen, f"{key} is in {seen[key]} and in {name}"
            seen[key] = name
            namespace, _, rest = key.partition(".")
            assert namespace in NAMESPACES, f"{key}: unknown namespace"
            assert rest and rest.strip() == rest, f"{key}: no name after the namespace"
    # the file a key lives in follows its namespace (one place for each kind of term)
    homes = {
        "screen": "screens.json",
        "concept": "concepts.json",
        "control": "concepts.json",
        "field": "fields.json",
        "operation": "operations.json",
        "dimension": "dimensions.json",
        "metric": "metrics.json",
        "state": "vocabulary.json",
        "section": "vocabulary.json",
        "family": "vocabulary.json",
        "reason": "vocabulary.json",
        "word": "words.json",
    }
    assert {key: seen[key] for key in seen if seen[key] != homes[key.split(".")[0]]} == {}


def test_a_duplicate_key_is_refused_by_the_loader(tmp_path: Path) -> None:
    """The loader sees a repeated key (a plain `json.loads` would keep the last one without a word)."""
    (tmp_path / "x.json").write_text('{"a.b": {}, "a.b": {}}', encoding="utf-8")

    def no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        keys = [k for k, _ in pairs]
        assert not [k for k, n in Counter(keys).items() if n > 1], "duplicate"
        return dict(pairs)

    with pytest.raises(AssertionError, match="duplicate"):
        json.loads((tmp_path / "x.json").read_text(encoding="utf-8"), object_pairs_hook=no_duplicates)


# ----------------------------------------------------------------------------- the sources


def test_every_source_is_a_heading_that_exists_in_a_design_document() -> None:
    bad = {key: why for key, e in glossary().items() if (why := source_problems(e))}
    assert bad == {}, "\n".join(f"{k}: {v[0]}" for k, v in bad.items())


def test_the_documents_the_glossary_cites_are_many_not_one() -> None:
    cited = Counter(e["source"]["doc"] for e in glossary().values())
    assert len(cited) >= 12, cited
    assert all(doc.startswith("docs/design/") for doc in cited)
    assert (
        sum(1 for e in glossary().values() if "quote" in e["source"]) >= 60
    )  # most entries rest on words of the document


def test_the_heading_normaliser_reads_a_link_as_its_text() -> None:
    assert (
        normalise("M7で変えた構成（実装済み、[ADR-0067](../dev/adr/0067-m7-plan.md)）")
        == "M7で変えた構成（実装済み、ADR-0067）"
    )
    assert normalise("  1.   役割の分担 ") == "1. 役割の分担"


@pytest.mark.parametrize(
    ("label", "source", "expected"),
    [
        ("a missing document", {"doc": "docs/design/99-none.md", "heading": "x"}, "does not exist"),
        (
            "a document outside docs/design",
            {"doc": "docs/dev/PLAN.md", "heading": "x"},
            "not a design document",
        ),
        (
            "a heading that is not there",
            {"doc": "docs/design/06-evaluation.md", "heading": "存在しない節"},
            "has no heading",
        ),
        (
            "a quote that is not there",
            {"doc": "docs/design/06-evaluation.md", "heading": "評価の不変条件", "quote": "この文は無い"},
            "is not inside the section",
        ),
        (
            "an extra key",
            {"doc": "docs/design/06-evaluation.md", "heading": "評価の不変条件", "url": "x"},
            "not {doc",
        ),
    ],
)
def test_the_source_check_finds_each_fault(label: str, source: dict[str, str], expected: str) -> None:
    found = source_problems({"source": source})
    assert found and expected in found[0], (label, found)


def test_the_source_check_accepts_a_real_heading_and_a_real_quote() -> None:
    good = {
        "doc": "docs/design/06-evaluation.md",
        "heading": "評価の不変条件",
        "quote": "台形積分のPR-AUCと混同しない",
    }
    assert source_problems({"source": good}) == []
    section = {"doc": "docs/design/15-orchestration-and-tuning.md", "heading": "6. パラメータ探索（Optuna）"}
    assert source_problems({"source": section}) == []


# ----------------------------------------------------------------------------- what the text must not say


def test_no_entry_holds_a_forbidden_phrase() -> None:
    bad = {k: found for k, e in glossary().items() if (found := forbidden_in(entry_text(e)))}
    assert bad == {}, "\n".join(f"{k}: {v}" for k, v in bad.items())


@pytest.mark.parametrize(
    ("text", "why"),
    [
        ("driftがあれば自動で再学習します", "automatic"),
        ("この値は保証される", "guarantee"),
        ("この操作は安全です", "safe"),
        ("操作は保護されて安全", "safe"),
        ("本番でも使える", "production"),
        ("必ず元に戻る", "absolute"),
        ("評価に合格した候補", "pass or fail"),
        ("この候補は配備してよい", "advice"),
        ("再学習するべきだ", "recommendation"),
        ("劣化の原因は入力の変化です", "cause"),
        ("特徴の追加のため精度が上がった", "causal"),
        ("The operations are secured", "safe"),
        ("Sign in to operate", "login"),
    ],
)
def test_the_phrase_check_finds_each_kind_of_claim(text: str, why: str) -> None:
    assert forbidden_in(text), f"nothing found in {text!r} ({why})"


def test_the_phrase_check_leaves_plain_descriptions_alone() -> None:
    for text in (
        "kill switchを立て、台帳が自分のものと示すactive jobを止める操作。",
        "driftだけで再学習や昇格は始まらない。診断の起点として読む。",
        "passの語は、配備してよいという判断ではない。",
        "このMacからこのコンソールのportに届く誰でも、起動時に解決した主体として実行される。",
    ):
        assert forbidden_in(text) == [], text


def test_no_entry_names_an_unimplemented_capability_without_a_negation_or_a_pointer() -> None:
    bad = {k: found for k, e in glossary().items() if (found := unimplemented_claims(entry_text(e)))}
    assert bad == {}, "\n".join(f"{k}: {v}" for k, v in bad.items())


@pytest.mark.parametrize(
    "text",
    [
        "コンソールからpermitを発行する。",
        "コンソールから受入評価を実行する。",
        "ラベルの訂正はここで行う。",
        "second reviewを記録する。",
        "Temporal UIを埋め込んで表示する。",
        "並列trialで探索する。",
        "ONNXが既定のbackend。",
        "止めたjobを再開する。",
        "Firefoxでも確認した。",
    ],
)
def test_the_capability_check_finds_a_claim_of_something_not_implemented(text: str) -> None:
    assert unimplemented_claims(text), text


def test_the_capability_check_accepts_the_same_words_with_a_negation_or_a_pointer() -> None:
    for text in (
        "このコンソールには、permitを発行・失効する操作はない。",
        "ラベルの訂正・付与とsecond reviewはreview画面（:8200）で行う。",
        "並列trialは無い。",
        "取り消したjobを再開する操作は無い。",
    ):
        assert unimplemented_claims(text) == [], text


def test_the_entries_that_matter_say_what_they_must() -> None:
    entries = glossary()
    # the open operations: nothing reads them as safe, and each says who can run them and that nobody logs in
    for key in (k for k in entries if k.startswith("operation.")):
        facts = entries[key]["operation"]
        assert "このMac" in facts["who"] and "このコンソール" in facts["who"], key
        assert "ログインは無く" in facts["who"], key
        assert "監査" in facts["audit"], key
        assert re.search(r"Stop|Resume|戻せ|再開|取り消|無い|出し直", facts["undo"]), key
    # permits are viewed, not issued here
    permit = entries["concept.permit"]
    assert (
        "操作はない" in permit["caution"]
        and "factory permit" in permit["caution"]
        and ":8200" in permit["caution"]
    )
    # the dev value of a search is optimistic and is not an acceptance result
    for key in ("metric.dev_objective_value", "metric.best_dev_value", "concept.optimistic_dev_value"):
        text = entry_text(entries[key])
        assert "楽観的" in text, key
    assert "受入" in entries["metric.dev_objective_value"]["caution"]
    # drift is a starting point, never a trigger
    assert (
        "再学習や昇格は始まらない" in entries["word.drift"]["caution"] + entries["concept.drift"]["caution"]
    )
    # an explanation is a diagnostic, not a cause or a verdict
    assert "因果の証明でも合否の根拠でもない" in entries["word.faithful"]["caution"]
    # a state that is not measured is not zero
    assert "0" in entries["state.not_measured"]["meaning"] and "0" in entries["state.refused"]["caution"]
    # the cost of Claude is an estimate
    assert "推定" in entries["metric.claude_cost_usd"]["meaning"]
    # a fixed candidate is not a verdict
    assert "意味しない" in entries["concept.candidate"]["caution"]


def test_a_quote_inside_its_own_section_is_accepted() -> None:
    ok = {
        "doc": "docs/design/12-drift-detection.md",
        "heading": "受入の観点",
        "quote": "改善案件は成熟ラベルでの劣化か、人の判断を経てから発行される",
    }
    assert source_problems({"source": ok}) == []
    # a level-1 title with sections below it holds only its own preamble
    sections = parse_sections("# T\npreamble\n## A\nin a\n## B\nin b\n")
    assert [(lv, h, t.strip()) for lv, h, t in sections] == [
        (1, "T", "preamble"),
        (2, "A", "in a"),
        (2, "B", "in b"),
    ]


def test_a_title_is_cited_only_where_the_document_has_no_better_section() -> None:
    """Entries citing the bare title of a document: the document has no section at all, or the quote
    is in its preamble."""
    bare: dict[str, list[str]] = {}
    for key, entry in glossary().items():
        source = entry["source"]
        sections = parse_sections((ROOT / source["doc"]).read_text(encoding="utf-8"))
        title = next(h for lv, h, _ in sections if lv == 1)
        if normalise(source["heading"]) == title:
            bare.setdefault(source["doc"], []).append(key)
            if len(sections) > 1:
                assert source.get("quote"), (
                    f"{key}: cites the title of {source['doc']}, which has sections, with no quote"
                )
    # the documents 01-02 and 04-11 have only a title (03 has one section, 12-17 have sections that
    # the entries use)
    for doc in bare:
        sections = parse_sections((ROOT / doc).read_text(encoding="utf-8"))
        assert doc.split("/")[-1][:2] in {"01", "02", "03", "04", "05", "06", "07", "08", "09", "10", "11"}, (
            doc
        )
        assert len(sections) <= 2, f"{doc} has sections: cite them"
    assert (
        sum(len(v) for v in bare.values()) > 100
    )  # the explicit count: most entries rest on the short documents


# ----------------------------------------------------------------------------- the operations section
# The entries whose design source is `17-management-console.md` section 4 ("認証・権限・操作"). Until K07 that
# section still described the login that ADR-0073 decision 9 removed, so these entries were listed as stale.
# K07 rewrote the section (it keeps its heading) for the no-login contract, so the entries now rest on current
# text. The list is kept so that a section that goes back to describing the login, or an entry that stops
# citing the section, is noticed. The ADR source of each entry is decision 9 of ADR-0073.
OPERATIONS_SECTION = ("docs/design/17-management-console.md", "4. 認証・権限・操作")
OPERATIONS_ENTRIES = (
    "concept.cancel",
    "concept.last_operation",
    "concept.operating_actor",
    "concept.operations_bar",
    "field.at",
    "field.operations_state",
    "field.reason_text",
    "field.result",
    "field.review_decision",
    "field.target",
    "operation.cancel_job",
    "operation.resume",
    "operation.stop",
    "screen.operations",
)


def operations_section() -> str:
    return next(
        t
        for _, h, t in parse_sections((ROOT / OPERATIONS_SECTION[0]).read_text(encoding="utf-8"))
        if h == OPERATIONS_SECTION[1]
    )


def login_claims(text_: str) -> list[str]:
    """Sentences of `text_` that speak of the login, the session, the token or `--require-login` as something
    the console has: every one of them must say it is gone (無い, なし, 廃止, 受け取らない, 使わない)."""
    gone = re.compile(r"無い|無く|なし|廃止|受け取らない|使わない|不要|ありません|持たない")
    topic = re.compile(r"ログイン|--require-login|session cookie|/api/session|actor token|Sign in", re.I)
    return [
        sentence.strip()
        for sentence in re.split(r"[。\n]", text_)
        if topic.search(sentence) and not gone.search(sentence)
    ]


def test_the_operations_entries_rest_on_the_rewritten_section() -> None:
    entries = glossary()
    cites = sorted(
        k
        for k, e in entries.items()
        if (e["source"]["doc"], normalise(e["source"]["heading"])) == OPERATIONS_SECTION
    )
    with_adr = sorted(k for k, e in entries.items() if "adr" in e["source"])
    assert cites == sorted(OPERATIONS_ENTRIES), (
        "an entry that cites design 17 section 4 must be in OPERATIONS_ENTRIES (and the reverse)"
    )
    operations = sorted(k for k in entries if k.startswith("operation."))
    # these entries cite the ADR that is the current word; so does every operation (cancel_workflow and
    # review_decide rest on other documents for what they do)
    assert with_adr == sorted({*OPERATIONS_ENTRIES, *operations})
    for key in with_adr:
        adr = entries[key]["source"]["adr"]
        assert adr["doc"] == "docs/dev/adr/0073-console-usability.md" and adr["heading"].startswith(
            "9. ログインの廃止"
        )
        assert source_problems(entries[key]) == [], key


def test_the_operations_section_describes_no_login_and_the_entries_say_the_same() -> None:
    section = operations_section()
    assert "ログインは無い" in section, "the section says the console has no login"
    assert login_claims(section) == [], "the section must not describe the login as present"
    for key in OPERATIONS_ENTRIES:
        e = glossary()[key]
        flat = " ".join(str(v) for k2, v in e.items() if k2 in (*TEXT_FIELDS, "operation"))
        assert login_claims(flat) == [], f"{key} describes the login as present: {login_claims(flat)}"
    # what the section says about the roles is what the operation entries say
    for key, roles in (
        ("operation.stop", ("model_operator", "factory_admin")),
        ("operation.cancel_job", ("model_operator", "factory_admin")),
        ("operation.resume", ("model_operator", "factory_admin")),
    ):
        who = glossary()[key]["operation"]["who"]
        for role in roles:
            assert role in who or key == "operation.resume", (key, role)
            assert role in section, role
    assert "reviewer" in section and "保留・却下" in section
    assert "任意の" in section and "プロセス" in section, "the section names the limit (any local process)"


def test_a_section_that_describes_the_login_is_found() -> None:
    assert login_claims("ログインは無い。操作は認証なし。") == []
    assert login_claims("`--require-login` は廃止した。") == []
    assert login_claims("操作するときは actor token でログインする。")
    assert login_claims("`POST /api/session` でsession cookieを作る。")
    assert login_claims("Sign in から入る。")


def test_an_adr_source_must_be_a_real_adr_heading_with_a_real_quote() -> None:
    entry = {
        "source": {
            "doc": "docs/design/06-evaluation.md",
            "heading": "評価の不変条件",
            "adr": {"doc": "docs/dev/adr/0073-console-usability.md", "heading": "9. 存在しない節"},
        }
    }
    assert "has no heading" in source_problems(entry)[0]
    entry["source"]["adr"] = {"doc": "docs/design/06-evaluation.md", "heading": "評価の不変条件"}
    assert "not a ADR document" in source_problems(entry)[0]
    entry["source"]["adr"] = {
        "doc": "docs/dev/adr/0073-console-usability.md",
        "heading": "決定",
        "quote": "この文は無い",
    }
    assert "is not inside the section" in source_problems(entry)[0]


# ----------------------------------------------------------------------------- the text says what is true


def test_an_operation_chip_says_plainly_that_an_agents_call_cannot_be_told_apart_and_implies_no_protection() -> (  # noqa: E501
    None
):
    """ADR-0073 decision 9 / D-3: an agent's curl runs as the resolved human subject; only a hook
    and the audit exist."""
    for key, entry in glossary().items():
        if not key.startswith("operation."):
            continue
        who = entry["operation"]["who"]
        assert "区別できず" in who and "その人の名前で実行される" in who, key
        assert "hookは補助" in who and "事後の監査" in who, key
        assert "agentのprocessがAPIを呼ぶことは止めない" in who, key
        assert not re.search(r"agentとserviceの役割は拒否", who), (
            key
        )  # the old wording that read as protection
        assert not re.search(
            r"(?:拒否|防ぐ|防止|守る|守られ|保護|遮断)(?:される|する|できる|します)",
            who.replace("止めない", ""),
        ), key
    for key in ("concept.operating_actor", "field.role"):
        text = glossary()[key]["caution"]
        assert "agentのprocess" in text and ("区別できない" in text or "止まらない" in text), key


NON_STATE_WORDS = [
    "lite",
    "standard",
    "extended",
    "legacy",
    "sklearn",
    "xgboost",
    "lightgbm",
    "onnxruntime",
    "torch",
    "numpy",
    "skops",
    "ubjson",
    "json",
    "lightgbm_text",
    "onnx",
    "safetensors",
    "npz",
    "pass",
    "fail",
    "faithful",
    "unfaithful",
    "native_logical",
    "isolated_vm",
    "no_drift",
    "drift",
    "ok",
    "quality_failure",
    "winner",
    "no_detectable_difference",
    "invalid",
    "mechanism_checked",
    "verified",
    "digest_mismatch",
    "set",
    "clear",
]
STATE_READING = "状態を示す語。記録された最後の状態として読む。"


def test_a_word_that_is_not_a_state_is_not_read_as_one() -> None:
    entries = glossary()
    for word in NON_STATE_WORDS:
        reading = entries[f"word.{word}"]["reading"]
        assert reading != STATE_READING, f"word.{word} is read as a state"
        assert not entries[f"word.{word}"]["caution"].startswith("記録された状態で"), word
    kinds = {
        "profile": ("lite", "standard", "extended"),
        "backend": ("sklearn", "xgboost", "lightgbm", "onnxruntime", "torch", "numpy", "legacy"),
        "保存形式": ("skops", "ubjson", "json", "lightgbm_text", "onnx", "safetensors", "npz"),
        "隔離": ("native_logical", "isolated_vm"),
        "判定": ("pass", "fail", "faithful", "unfaithful", "winner", "invalid", "drift", "no_drift"),
    }
    for kind, words in kinds.items():
        assert len({entries[f"word.{w}"]["reading"] for w in words}) <= 2, kind
        assert all(kind in entries[f"word.{w}"]["reading"] or kind == "判定" for w in words), kind
    # what remains of the state reading is a real state (a job, workflow, stage, loop, operation,
    # request or permit status)
    sharing = [k for k, e in entries.items() if k.startswith("word.") and e["reading"] == STATE_READING]
    assert not set(sharing) & {f"word.{w}" for w in NON_STATE_WORDS}
    assert len(sharing) >= 60


def test_every_section_has_a_caution_of_its_own() -> None:
    cautions = {k: e["caution"] for k, e in glossary().items() if k.startswith("section.")}
    from mlops_factory.console.readmodels import models

    # one entry per section of the read models, derived from the code (I09), not a hand-written count
    assert set(cautions) == {f"section.{s}" for s in get_args(models.Section)}
    assert len(set(cautions.values())) == len(cautions), "two sections share a caution"
    assert not [k for k, c in cautions.items() if c.split("、")[-1] == "運用のエラーと品質は別の区分。"]
    assert "A/B" in cautions["section.routes"] and "Blue-Green" in cautions["section.routes"]
    assert "CLI" in cautions["section.permits"] and ":8200" in cautions["section.permits"]


def test_a_reason_says_what_to_do_next_or_that_no_step_is_defined() -> None:
    from mlops_factory.console.readmodels import models

    reasons = {k: e["caution"] for k, e in glossary().items() if k.startswith("reason.")}
    assert set(reasons) == {f"reason.{r}" for r in get_args(models.Reason)}  # derived from the code (I09)
    for key, caution in reasons.items():
        assert "次の手：" in caution, key
        step = caution.split("次の手：", 1)[1]
        assert len(step) > 12 and (
            "待つ" in step or "定義" in step or "人が" in step or "要らない" in step
        ), key
    assert len(set(reasons.values())) == len(reasons)


def test_the_review_and_ab_and_release_entries_follow_the_code() -> None:
    entries = glossary()
    resolved = entries["metric.resolved"]
    text = resolved["meaning"] + resolved["caution"]
    assert "labelled" in text and "confirmed" in text
    assert "hold" in resolved["caution"] and "held" in resolved["caution"] and "reject" in resolved["caution"]
    assert "hold・rejectなどの判断が記録された" not in text
    assert "open・held・disputed" in entries["metric.waiting"]["meaning"]
    assert "終了していない" in entries["metric.operations_active"]["meaning"]
    assert "started状態" not in entries["metric.operations_active"]["reading"]
    stage = entries["concept.release_operations_in_progress"]
    assert (
        "A/B" in stage["reading"]
        and "別の状態" in stage["reading"]
        and "shadowやA/Bでの検証" not in stage["reading"]
    )
    for key in ("metric.inference_latency_p50", "metric.inference_latency_p95"):
        assert "ok" in entries[key]["meaning"] and "含まない" in entries[key]["caution"], key
    for key in ("metric.router_latency_p50", "metric.router_latency_p95"):
        assert (
            "statusを区別しない" in entries[key]["reading"] + entries[key]["meaning"]
            or "区別せず" in entries[key]["reading"]
        ), key
    assert (
        "入力に含まれる" in entries["metric.record_count"]["meaning"]
        and "受け付けた" not in entries["metric.record_count"]["caution"]
    )
    approved = entries["dimension.approved_by"]["caution"]
    for part in ("失効", "使用済み", "現行release", "候補", "配備対象"):
        assert part in approved, part
