"""I09 (ADR-0078 decision 5): the document tests compare the documents with values DERIVED from the code and
the tasks, not with hand-written counts, lists, fixed digests or copies of evidence numbers.

Before I09, adding a console screen meant editing every document test that wrote down the 18 labels or the
number 18, and editing a Japanese glossary entry (or adding one for a new screen) meant re-pinning a SHA-256
of the whole file. The facts now come from one place each:

* the screens (paths, English and Japanese labels, navigation keys, detail screens): the declaration
  `console/src/screens.json` (I08), read with `mlops_factory.console.screens.load`;
* the tasks of a milestone and their states: `tasks/*.yaml`, read with
  `mlops_factory.harness.tasks.all_tasks`;
* the commands: the Typer app and the Makefile (already derived by K05: `command_tree`, `make_targets`);
* the numbers of a verification (`S1 a/b`): `tasks/evidence/<ID>.json`. Decision: the documents KEEP their
  copies of these numbers and every copy is compared with the evidence (a derived value, not a literal of a
  test). I09 widens the comparison from the H/Y/K/T tasks of K06/K07 to every task id in the user documents,
  the design documents and the overview documents; a copy after an id that is no task, or after a task with
  no evidence or not done, is an over-claim;
* the Japanese glossary: a per-entry snapshot generated into `test_y27_glossary_en.py` with an update command
  that adds new entries and refuses an unnamed rewording (it replaces the eight per-file SHA-256 digests).

I09-S1 (`test_i09_s1_*`): a scan of the document tests finds no literal pin outside an explicit allow-list
(each entry with its reason, and an entry that no longer matches fails, so the list does not rot); each kind
of pin the scan looks for is found in a small example (the scan is not blind); and the converted checks follow
the derived value: a fictional screen added to the declaration makes them fail without any edit of a test.

I09-S2 (`test_i09_s2_*`): the mistakes the old checks rejected are still rejected. Each example below is a
concrete wrong document (the real document, doctored) that the check BEFORE I09 rejected; this was run
against the pre-I09 copies of the test files when the checks were replaced (I09's report names them), and is
kept here as a test of the check after I09: over-claims, language parity, links and existence, the screens
the guide names, the number it states, the Japanese glossary, and the evidence numbers.

Nothing here uses the network or starts a process.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import io
import json
import re
import sys
import tokenize
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    from mlops_factory.console.screens import Declaration

ROOT = Path(__file__).resolve().parents[2]
UNIT = ROOT / "tests" / "unit"
GUIDE = ROOT / "docs/user/guides/console.md"
ADVANCED = ROOT / "docs/user/guides/advanced.md"


# ------------------------------------------------------------------------------- the derived facts
# The product modules are imported inside the functions (not at the import of this file).


def declaration() -> Declaration:
    """The one declaration of the console's screens (I08)."""
    from mlops_factory.console import screens

    return screens.load(screens.disk_reader(ROOT))


def milestones() -> dict[str, str]:
    """task id -> its milestone, from tasks/*.yaml."""
    from mlops_factory.harness.tasks import all_tasks

    return {t.id: t.milestone for t in all_tasks(ROOT).values()}


def task_states() -> dict[str, str]:
    """task id -> its status, from tasks/*.yaml."""
    from mlops_factory.harness.tasks import all_tasks

    return {t.id: t.status for t in all_tasks(ROOT).values()}


def evidence() -> dict[str, dict[str, Any]]:
    """task id -> its evidence record, from tasks/evidence/*.json."""
    return {
        p.stem: json.loads(p.read_text(encoding="utf-8"))
        for p in sorted((ROOT / "tasks/evidence").glob("*.json"))
    }


def _load_sibling(name: str) -> Any:
    """A document test module, loaded by path (the suite runs in importlib mode) to reuse its checkers."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, UNIT / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


# ------------------------------------------------------------------------------- the document tests


def document_tests() -> list[Path]:
    """The tests that check documents: test_k*, test_docs*, and the test_y* that read the documents or the
    glossary. The `*_mutations.py` files are left out: they mutate the console's code (not documents), and
    I03 pins the digests of their tests (`tests/unit/test_i03_mutation_split.py`)."""
    out = [*UNIT.glob("test_k*.py"), *UNIT.glob("test_docs*.py")]
    for path in UNIT.glob("test_y*.py"):
        body = text(path)
        if re.search(r"""["'/]docs/|glossary""", body):
            out.append(path)
    return sorted(p for p in out if not p.name.endswith("_mutations.py"))


# ------------------------------------------------------------------------------- the scan for literal pins

# 12 to 64 hex characters, either case, with at least one digit and one letter (not a word, not a number),
# standing alone: a part of a synthetic id (`job-0123456789abcdef`, a UUID's group, `fct_...`) is not a digest
HEX_DIGEST = re.compile(
    r"(?<![0-9A-Za-z_-])(?=[0-9a-fA-F]*\d)(?=[0-9a-fA-F]*[a-fA-F])[0-9a-fA-F]{12,64}(?![0-9A-Za-z_-])"
)
TASK_ID = re.compile(r"[A-Z]\d{2}")
SCENARIO_COPY = re.compile(r"(?<![A-Za-z0-9])([A-Z]\d{2})(?!\d).{0,40}?S\d\s*(?:[:：=]|は|が)?\s*\d+/\d+")
GENERATED = re.compile(r"^# @generated (\S+) begin\b.*?^# @generated \1 end$", re.M | re.S)
COMPARE_OPS = {"==", "!=", ">=", "<=", "<", ">"}
# the generated blocks the scan leaves out: block name -> the one file it may be in. Every other block is
# scanned like hand-written text and reported (a new kind of block is a decision of I09's allow-list).
KNOWN_BLOCKS: dict[str, str] = {"ja-snapshot": "tests/unit/test_y27_glossary_en.py"}
NEAR_COMPLETE_MISSING = 2  # a list naming all screens but two is still a hand-written list of the screens


@dataclass(frozen=True)
class Pin:
    file: str
    kind: str
    detail: str
    literal: str  # the literal text itself: the allow-list is keyed on its digest

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.file, self.kind, hashlib.sha256(self.literal.encode("utf-8")).hexdigest()[:16])


def _outside_generated(source: str, name: str) -> tuple[str, list[str]]:
    """The source without its KNOWN generated blocks (written by a command, not by hand; the lines stay), and
    the names of the other blocks (they stay in the text and are scanned)."""
    unknown: list[str] = []

    def drop(m: re.Match[str]) -> str:
        if KNOWN_BLOCKS.get(m.group(1)) == name:
            return "\n" * m.group(0).count("\n")
        unknown.append(m.group(1))
        return m.group(0)

    return GENERATED.sub(drop, source), unknown


def _tokens(source: str) -> list[tokenize.TokenInfo]:
    return list(tokenize.generate_tokens(io.StringIO(source).readline))


SCREEN_WORDS = re.compile(r"(?i)nav|label|screen|route|view|画面|項目")
TEXT_TOKENS = {tokenize.STRING, getattr(tokenize, "FSTRING_MIDDLE", tokenize.STRING)}


def screen_count_pins(source: str, count: int) -> list[tuple[str, str]]:
    """A comparison with the number of screens about screens (`len(nav) == 18`: the statement, or the three
    lines after it, speaks of navigation, labels, screens, routes or views), or a string or f-string that
    states the number (`"ナビは 18 項目"`, `f"the 18 navigation items of {x}"`). Comments are history and are
    not looked at; the same number about something else (18 card slots) is not a pin of the screens."""
    out = []
    lines = source.splitlines()
    tokens = [t for t in _tokens(source) if t.type not in (tokenize.NL, tokenize.NEWLINE, tokenize.COMMENT)]
    words = rf"(?<![\d.])({count})\s*(?:画面|項目|screens?|navigation|nav entries|views)"
    for i, tok in enumerate(tokens):
        if tok.type == tokenize.NUMBER and tok.string == str(count):
            near = {tokens[j].string for j in (i - 1, i + 1) if 0 <= j < len(tokens)}
            context = "\n".join(lines[tok.start[0] - 1 : tok.start[0] + 3])
            if near & COMPARE_OPS and SCREEN_WORDS.search(re.sub(r"#.*", "", context)):
                out.append((f"line {tok.start[0]}: compares with {count}", lines[tok.start[0] - 1].strip()))
        elif tok.type in TEXT_TOKENS and re.search(words, tok.string):
            out.append((f"line {tok.start[0]}: states {count} in {tok.string[:50]}", tok.string))
    return out


def screen_list_pins(source: str, decl: Declaration) -> list[tuple[str, str]]:
    """The file names (almost) every screen in literals, in double or single quotes: every English label,
    every Japanese label, every navigation path or every detail route, or all of one of them but two."""
    lists = {
        "every English label": [s.label["en"] for s in decl.screens],
        "every Japanese label": [s.label["ja"] for s in decl.screens],
        "every navigation path": [s.path for s in decl.screens if s.path != "/"],
        "every detail route": [d.path for d in decl.details()],
    }
    out = []
    for what, words in lists.items():
        named = sum(f'"{w}"' in source or f"'{w}'" in source for w in words)
        if words and named >= max(len(words) - NEAR_COMPLETE_MISSING, 5):
            out.append((what, what))
    return out


def task_list_pins(source: str, milestone_of: Mapping[str, str], least: int = 5) -> list[tuple[str, str]]:
    """A literal tuple, list or set of at least `least` task ids of one milestone, or a dict keyed by them
    (a list that tasks/*.yaml already holds)."""
    out = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Tuple | ast.List | ast.Set):
            elts: list[ast.expr | None] = list(node.elts)
        elif isinstance(node, ast.Dict):
            elts = list(node.keys)
        else:
            continue
        ids = [e.value for e in elts if isinstance(e, ast.Constant) and isinstance(e.value, str)]
        if len(ids) != len(elts) or len(ids) < least or not all(TASK_ID.fullmatch(i) for i in ids):
            continue
        found = {milestone_of.get(i) for i in ids}
        if len(found) == 1 and None not in found:
            literal = ast.get_source_segment(source, node) or ""
            out.append((f"line {node.lineno}: {len(ids)} tasks of {found.pop()}", literal))
    return out


def evidence_copy_pins(source: str) -> list[tuple[str, str]]:
    """A string with a task id and an `S<n> a/b` written outside a self-check that builds its own evidence (a
    copy of a real evidence number into a test); the parts of an f-string count as strings."""
    tree = ast.parse(source)
    synthetic: set[int] = set()
    for fn in ast.walk(tree):
        if isinstance(fn, ast.FunctionDef) and "tests_passed" in (ast.get_source_segment(source, fn) or ""):
            synthetic |= set(range(fn.lineno, (fn.end_lineno or fn.lineno) + 1))
    out = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and node.lineno not in synthetic
            and SCENARIO_COPY.search(node.value)
        ):
            out.append((f"line {node.lineno}: {node.value[:60]!r}", node.value))
    return out


def digest_pins(source: str) -> list[tuple[str, str]]:
    return [
        (f"line {source.count(chr(10), 0, m.start()) + 1}: {m.group(0)[:12]}…", m.group(0))
        for m in HEX_DIGEST.finditer(source)
    ]


def scan(source: str, name: str, decl: Declaration, milestone_of: Mapping[str, str]) -> list[Pin]:
    """Every literal pin of one test file's text (its known generated blocks left out)."""
    hand, unknown = _outside_generated(source, name)
    found = [
        Pin(name, "generated block", f"block {b!r} is not a known block of this file", b) for b in unknown
    ]
    for kind, hits in (
        ("fixed digest", digest_pins(hand)),
        ("screen list", screen_list_pins(hand, decl)),
        ("screen count", screen_count_pins(hand, len(decl.screens))),
        ("task list", task_list_pins(hand, milestone_of)),
        ("evidence copy", evidence_copy_pins(hand)),
    ):
        found += [Pin(name, kind, detail, literal) for detail, literal in hits]
    return found


def literal_pins(path: Path, decl: Declaration, milestone_of: Mapping[str, str]) -> list[Pin]:
    return scan(text(path), path.relative_to(ROOT).as_posix(), decl, milestone_of)


# What stays literal: (file, kind, the first 16 hex of the SHA-256 of the literal) -> (how many times that
# literal is in the file, the reason). Keyed on the literal's content, so a second literal of the same kind
# in the same file is not hidden by an entry, and counted, so a copy of an allowed literal is not either.
ALLOWED: dict[tuple[str, str, str], tuple[int, str]] = {
    ("tests/unit/test_k07_m9_docs.py", "fixed digest", "4ec586a5dcf34257"): (
        1,
        "the text of ADR-0071 as it was when K07 began: the original decision must never change (an ADR is"
        " amended by a note, not rewritten), so no screen, task or evidence ever moves this digest",
    ),
    ("tests/unit/test_k07_m9_docs.py", "fixed digest", "39fb013601943d03"): (
        1,
        "the text of ADR-0072 as it was when K07 began (same reason as ADR-0071)",
    ),
    ("tests/unit/test_k05_m7_docs.py", "task list", "0ddcd52b51272a1c"): (
        1,
        "ADR_SCOPE of ADR-0068: the tasks the ADR names, as it wrote them (a closed milestone; the relation"
        " of an ADR to its tasks is the ADR's decision, which tasks/*.yaml does not hold)",
    ),
    ("tests/unit/test_k05_m7_docs.py", "task list", "6a5c2cddf01f6143"): (
        1,
        "ADR_SCOPE of ADR-0070 (same reason as ADR-0068)",
    ),
    ("tests/unit/test_k05_m7_docs.py", "task list", "da7f958ee7c678aa"): (
        1,
        "ADR_SCOPE of ADR-0071 (same reason as ADR-0068)",
    ),
    ("tests/unit/test_y18_resource_links.py", "screen list", "105c5b7584721201"): (
        1,
        "every detail route: a deliberate review of the routes by id, kept by hand on purpose (I08 lists"
        " the file in INDEPENDENT_PINS of test_i08_screen_registry.py): a new detail screen is a security"
        " decision",
    ),
}


def allow_problems(pins: Iterable[Pin], allowed: Mapping[tuple[str, str, str], tuple[int, str]]) -> list[str]:
    """Why the pins found are not exactly the allowed ones: a pin not allowed, an allowed literal found more
    or fewer times than its entry says (a copy, or an entry that matches nothing any more)."""
    pins = list(pins)
    seen = Counter(p.key for p in pins)
    out = sorted({f"{p.file}: {p.kind}: {p.detail} [{p.key[2]}]" for p in pins if p.key not in allowed})
    for key, (times, _reason) in allowed.items():
        if seen[key] != times:
            out.append(f"{key}: allowed {times} time(s), found {seen[key]}")
    return out


# ------------------------------------------------------------------------------- the generated blocks


def generated_block_problems(source: str, name: str, renderers: Mapping[str, Callable[[], str]]) -> list[str]:
    """Each known generated block of the file is exactly what its update command renders now."""
    out = []
    for m in GENERATED.finditer(source):
        block = m.group(1)
        if KNOWN_BLOCKS.get(block) != name:
            continue
        if block not in renderers:
            out.append(f"{name}: no renderer for the block {block!r}")
        elif m.group(0) != renderers[block]():
            out.append(f"{name}: the block {block!r} is not what its update command renders")
    return out


def block_renderers() -> dict[str, Callable[[], str]]:
    y27 = _load_sibling("test_y27_glossary_en")
    return {"ja-snapshot": lambda: y27.render_snapshot(y27.snapshot_of(y27.japanese_raw()))}


# ------------------------------------------------------------------------------- evidence copies in documents

COPY_ID = re.compile(r"(?<![A-Za-z0-9])([A-Z]\d{2})(?!\d)")
SCENARIO_COUNT = re.compile(r"S(\d)\s*(?:[:：=]|は|が)?\s*(\d+)/(\d+)")


def evidence_copy_problems(
    doc: str, name: str, records: Mapping[str, Mapping[str, Any]], states: Mapping[str, str]
) -> tuple[list[str], int]:
    """Every `S<n> a/b` that follows a task id is the (tests_passed, tests_matched) of that task's evidence; a
    table row speaks about the task of its first cell. A count after an id that is no task, after a task
    with no evidence, or after a task that is not done claims a verification that is not recorded (an
    over-claim)."""
    out: list[str] = []
    checked = 0
    for no, line in enumerate(doc.splitlines(), 1):
        lead = re.match(r"\|\s*\**" + COPY_ID.pattern, line)
        fixed = lead.group(1) if lead else None
        current: str | None = None
        for m in re.finditer(COPY_ID.pattern + "|" + SCENARIO_COUNT.pattern, line):
            if m.group(1):
                current = fixed or m.group(1)
                continue
            if current is None:
                continue
            checked += 1
            copy = f"{name}:{no}: {current} S{m.group(2)} {m.group(3)}/{m.group(4)}"
            if current not in states:
                out.append(f"{copy}: {current} is no task of tasks/*.yaml")
            elif current not in records:
                out.append(f"{copy}: {current} has no evidence (an over-claim of a verification)")
            elif states[current] != "done":
                out.append(f"{copy}: {current} is {states[current]} (an over-claim of a verification)")
            else:
                counts = {
                    s["id"]: (s["tests_passed"], s["tests_matched"]) for s in records[current]["scenarios"]
                }
                want = counts.get(f"{current}-S{m.group(2)}")
                if want != (int(m.group(3)), int(m.group(4))):
                    out.append(f"{copy}, the evidence has {want}")
    return out, checked


def public_documents() -> list[Path]:
    """The user documents, the design documents and the overview documents (not the dated dev records)."""
    docs = [ROOT / n for n in ("README.md", "MLOPS_FACTORY.md", "ARCHITECTURE.md", "DEVELOPMENT.md")]
    docs += sorted((ROOT / "docs/user").rglob("*.md")) + sorted((ROOT / "docs/design").rglob("*.md"))
    return docs


# ------------------------------------------------------------------------------- a fictional screen

FICTIONAL_SCREEN: dict[str, Any] = {
    "path": "/lineage",
    "view": "Lineage",
    "group": "develop",
    "heading": "Lineage of candidates",
    "navKey": "lineage",
    "label": {"en": "Lineage", "ja": "系譜"},
    "purposeKey": "lineage",
    "purpose": {"en": "Where a candidate came from", "ja": "候補の由来"},
    "details": [],
    "api": {"/api/lineage": "global"},
}


@pytest.fixture
def fictional_screen(monkeypatch: pytest.MonkeyPatch) -> Declaration:
    """The declaration read by every converted test has one more screen (the files on disk are untouched)."""
    from mlops_factory.console import screens

    real = screens.disk_reader

    def reader(root: Path) -> Callable[[str], str | None]:
        read = real(root)

        def patched(rel: str) -> str | None:
            body = read(rel)
            if rel != screens.DECLARATION or body is None:
                return body
            doc = json.loads(body)
            doc["screens"].append(FICTIONAL_SCREEN)
            return json.dumps(doc, ensure_ascii=False)

        return patched

    monkeypatch.setattr(screens, "disk_reader", reader)
    return screens.load(screens.disk_reader(ROOT))


# ======================================================================================= I09-S1


def test_i09_s1_no_literal_pin_remains_in_the_document_tests_outside_the_allow_list() -> None:
    decl, milestone_of = declaration(), milestones()
    files = document_tests()
    assert len(files) >= 20 and any(p.name.startswith("test_y27") for p in files), [p.name for p in files]
    pins = [pin for path in files for pin in literal_pins(path, decl, milestone_of)]
    assert allow_problems(pins, ALLOWED) == []
    for key, (times, reason) in ALLOWED.items():
        assert times >= 1 and len(reason) > 40, f"{key}: the reason must say why the literal stays"
    renderers = block_renderers()
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        assert generated_block_problems(text(path), rel, renderers) == []
    assert set(KNOWN_BLOCKS) == set(renderers), "every known block has the renderer of its update command"


def test_i09_s1_the_scan_finds_each_kind_of_pin_and_not_the_derived_form() -> None:
    decl, milestone_of = declaration(), milestones()
    n = len(decl.screens)
    labels = ", ".join(f'"{s.label["en"]}"' for s in decl.screens)
    m11 = sorted(t for t, m in milestone_of.items() if m == "M11")
    examples = {
        "fixed digest": 'PIN = "' + "a1" * 32 + '"\n',
        "screen list": f"SCREENS = ({labels})\n",
        "screen count": f"assert len(nav) == {n}\n",
        "task list": "TASKS = (" + ", ".join(f'"{t}"' for t in m11[:6]) + ")\n",
        "evidence copy": 'ROW = "| Y17 | done | S1 59/59 |"\n',
        "generated block": "# @generated other begin (update: x)\nX = 1\n# @generated other end\n",
    }
    for kind, source in examples.items():
        pins = scan(source, "x", decl, milestone_of)
        assert [p.kind for p in pins] == [kind], (kind, pins)
    derived = (
        "labels = tuple(s.label['en'] for s in declaration().screens)\n"
        "assert len(nav) == len(labels)  # the 18 of M12 are history in a comment\n"
        "def test_selfcheck():\n"
        '    evidence = {"Y17": {"scenarios": [{"id": "Y17-S1", "tests_passed": 59, "tests_matched": 59}]}}\n'
        '    assert count("| Y17 | done | S1 59/59 |", evidence)\n'
    )
    assert scan(derived, "x", decl, milestone_of) == []


def test_i09_s1_the_scan_finds_the_pins_in_other_forms() -> None:
    """f-strings, single quotes, a list that lacks two screens, other lengths and cases of hex, dict keys."""
    decl, milestone_of = declaration(), milestones()
    n = len(decl.screens)

    def kinds(source: str) -> list[str]:
        return [p.kind for p in scan(source, "x", decl, milestone_of)]

    single = ", ".join(f"'{s.label['ja']}'" for s in decl.screens)
    near = ", ".join(f'"{s.label["en"]}"' for s in decl.screens[:-2])
    m11 = sorted(t for t, m in milestone_of.items() if m == "M11")
    assert kinds(f"JA = ({single})\n") == ["screen list"]
    assert kinds(f"EN = ({near})\n") == ["screen list"]
    assert kinds(f'M = f"the {n} navigation items of {{x}}"\n') == ["screen count"]
    assert kinds(f'M = f"ナビは {n} 項目 {{x}}"\n') == ["screen count"]
    assert kinds('D = "0123456789ab"\n') == ["fixed digest"]
    assert kinds('D = "0123456789ABCDEF"\n') == ["fixed digest"]
    assert kinds('W = "deadbeefcafe0"\n') == ["fixed digest"]
    assert kinds('NUMBER = "123456789012"\nWORD = "abcdefabcdef"\nID = "job-0123456789abcdef"\n') == []
    assert kinds("BY_TASK = {" + ", ".join(f'"{t}": 1' for t in m11[:6]) + "}\n") == ["task list"]
    # a block of a known name outside its own file is scanned like hand-written text
    block = (
        "# @generated ja-snapshot begin (update: x)\nD = '" + "a1" * 32 + "'\n# @generated ja-snapshot end\n"
    )
    assert sorted(kinds(block)) == ["fixed digest", "generated block"]
    assert scan(block, KNOWN_BLOCKS["ja-snapshot"], decl, milestone_of) == []


def test_i09_s1_an_allow_list_entry_does_not_hide_a_second_literal() -> None:
    allowed_pin = Pin("f.py", "fixed digest", "line 1: x", "ab" * 32)
    allowed = {allowed_pin.key: (1, "a reason long enough to say why the literal stays here")}
    assert allow_problems([allowed_pin], allowed) == []
    other = Pin("f.py", "fixed digest", "line 2: y", "ab" * 31 + "cd")
    assert allow_problems([allowed_pin, other], allowed), "another digest of the same kind and file"
    copy = Pin("f.py", "fixed digest", "line 3: x", "ab" * 32)
    assert allow_problems([allowed_pin, copy], allowed) == [f"{allowed_pin.key}: allowed 1 time(s), found 2"]
    assert allow_problems([], allowed) == [f"{allowed_pin.key}: allowed 1 time(s), found 0"]


def test_i09_s1_a_generated_block_must_be_what_its_command_renders() -> None:
    renderers = block_renderers()
    name = KNOWN_BLOCKS["ja-snapshot"]
    source = text(ROOT / name)
    assert generated_block_problems(source, name, renderers) == []
    first = re.search(r'^    "([^"]+)": "([0-9a-f]+)",$', source, re.M)
    assert first is not None
    edited = source.replace(first.group(0), f'    "{first.group(1)}": "{"0" * len(first.group(2))}",', 1)
    assert generated_block_problems(edited, name, renderers) == [
        f"{name}: the block 'ja-snapshot' is not what its update command renders"
    ]
    assert generated_block_problems(source, name, {}) == [f"{name}: no renderer for the block 'ja-snapshot'"]


def test_i09_s1_the_tests_import_the_product_modules_inside_the_tests() -> None:
    """The derived facts are read when a test runs, not when the file is collected."""
    for rel in ("tests/unit/test_i09_derived_facts.py", "tests/unit/test_y13_glossary_sources.py"):
        tree = ast.parse(text(ROOT / rel))
        top = [
            node.module or ""
            for node in tree.body
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("mlops_factory")
        ]
        top += [a.name for node in tree.body if isinstance(node, ast.Import) for a in node.names]
        assert not [m for m in top if m.startswith("mlops_factory")], (rel, top)


def test_i09_s1_the_screen_checks_take_their_expectation_from_the_declaration(
    fictional_screen: Declaration,
) -> None:
    """With one more screen in the declaration (and no test edited), every converted check expects it."""
    k05, k07, k12 = (
        _load_sibling(n) for n in ("test_k05_m7_docs", "test_k07_m9_docs", "test_k12_console_screenshots")
    )
    guide = text(GUIDE)
    assert k05.console_screens()[-1] == "Lineage"
    assert k05.screen_name_problems(guide, k05.console_screens()) == [
        "console.md does not name the screen 'Lineage'"
    ]
    n = len(fictional_screen.screens)
    assert k07.nav_count_problems(guide, n), "the guide's count is compared with the declared number"
    assert k12.ja_nav_labels()[-1] == ("lineage", "系譜")
    shell_ja = text(ROOT / "console/src/i18n/messages/ja/shell.ts")
    assert k12.catalog_problems(shell_ja, k12.ja_nav_labels()), "the catalog lacks the declared screen"
    # the whole tests fail too, until the code and the documents follow the declaration
    with pytest.raises(AssertionError):
        k05.test_the_console_screens_and_operations_in_the_guide_are_the_ones_in_the_code()
    with pytest.raises(AssertionError):
        k07.test_the_getting_started_facts_in_the_documents_are_the_nav_and_the_routes()
    with pytest.raises(AssertionError):
        k12.test_the_navigation_labels_the_tour_names_exist_in_the_japanese_catalog()


def test_i09_s1_the_screen_checks_pass_on_todays_declaration() -> None:
    k05, k07, k12 = (
        _load_sibling(n) for n in ("test_k05_m7_docs", "test_k07_m9_docs", "test_k12_console_screenshots")
    )
    decl = declaration()
    assert k05.console_screens() == tuple(s.label["en"] for s in decl.screens)
    assert k05.screen_name_problems(text(GUIDE), k05.console_screens()) == []
    assert k07.nav_count_problems(text(GUIDE), len(decl.screens)) == []
    assert k12.ja_nav_labels() == tuple((s.nav_key, s.label["ja"]) for s in decl.screens)


def test_i09_s1_the_japanese_glossary_is_checked_by_a_generated_snapshot_not_file_digests() -> None:
    y27 = _load_sibling("test_y27_glossary_en")
    assert not hasattr(y27, "JAPANESE_DIGESTS"), "the per-file digests are gone"
    source = text(UNIT / "test_y27_glossary_en.py")
    assert y27.pinned_snapshot(source) == y27.JAPANESE_SNAPSHOT
    files = y27.japanese_raw()
    current = y27.snapshot_of(files)
    assert set(current) == set(y27.JAPANESE_SNAPSHOT), "every Japanese entry is in the snapshot"
    # a new screen adds a glossary entry: the update command takes it in, no digest is edited by hand
    new_screen = {**files, "screens.json": {**files["screens.json"], "screen.lineage": {"term": "系譜"}}}
    grown = y27.snapshot_of(new_screen)
    problems = y27.snapshot_problems(grown, y27.JAPANESE_SNAPSHOT)
    assert problems == [f"screens.json screen.lineage: {y27.NEW} (run `{y27.UPDATE_COMMAND}`)"]
    updated = y27.updated_snapshot(grown, y27.JAPANESE_SNAPSHOT, set())
    assert y27.snapshot_problems(grown, updated) == []
    assert y27.pinned_snapshot(y27.replace_snapshot(source, updated)) == updated


def test_i09_s1_every_copy_of_an_evidence_number_in_the_documents_is_the_evidence() -> None:
    """Decision: the documents keep their `S<n> a/b` copies, and each one is compared with the evidence."""
    records, states = evidence(), task_states()
    checked = 0
    for path in public_documents():
        problems, n = evidence_copy_problems(text(path), path.relative_to(ROOT).as_posix(), records, states)
        assert problems == []
        checked += n
    assert checked >= 30, "the copies must really be found"


def test_i09_s1_the_milestone_task_lists_come_from_the_tasks() -> None:
    k13 = text(UNIT / "test_k13_quick_docs.py")
    assert "all_tasks(ROOT)" in k13 and 'milestone == "M11"' in k13
    assert task_list_pins(k13, milestones()) == []
    m11 = [t for t, m in milestones().items() if m == "M11"]
    assert {"H14", "A01", "A07"} <= set(m11), m11


# ======================================================================================= I09-S2
# Each mistake: (what is wrong, a function that builds the wrong document from the real one, the check
# after I09 that must reject it). Before I09 each was rejected by the check named in `was`.


@dataclass(frozen=True)
class Mistake:
    name: str
    was: str
    reject: Callable[[], list[str]]


def _drop(body: str, word: str) -> str:
    assert word in body, word
    return body.replace(word, "▲")


def _sub(body: str, old: str, new: str) -> str:
    """The document with `old` replaced; a mistake example whose `old` is gone is a broken example."""
    assert old in body and old != new, old
    return body.replace(old, new, 1)


def _last_label(lang: str) -> str:
    return declaration().screens[-1].label[lang]


def _mistakes() -> list[Mistake]:
    k05 = _load_sibling("test_k05_m7_docs")
    k07 = _load_sibling("test_k07_m9_docs")
    k09 = _load_sibling("test_k09_overview_docs")
    k12 = _load_sibling("test_k12_console_screenshots")
    k14 = _load_sibling("test_k14_m12_docs")
    y27 = _load_sibling("test_y27_glossary_en")
    guide, advanced = text(GUIDE), text(ADVANCED)
    n = len(declaration().screens)
    shell_ja = text(ROOT / "console/src/i18n/messages/ja/shell.ts")
    renamed = _sub(shell_ja, f'"{_last_label("ja")}"', '"改名"')
    ja = y27.japanese_raw()
    key = next(iter(ja["screens.json"]))
    reworded = {
        **ja,
        "screens.json": {**ja["screens.json"], key: {**ja["screens.json"][key], "meaning": "別の意味"}},
    }
    removed = {**ja, "screens.json": {k: v for k, v in ja["screens.json"].items() if k != key}}
    en = y27.english_files()
    records = evidence()
    y20_row = next(ln for ln in guide.splitlines() if "Y20 の verify（S1 " in ln)
    wrong_count = re.sub(r"S1 (\d+)/", lambda m: f"S1 {int(m.group(1)) - 1}/", y20_row, count=1)
    tree, targets = k05.command_tree(), k05.make_targets()
    states = task_states()
    known = set(states)
    no_evidence = next(t for t in sorted(states) if t not in records)  # a task never verified (e.g. todo)
    not_a_task = next(f"Z{i:02d}" for i in range(99, 0, -1) if f"Z{i:02d}" not in states)
    return [
        Mistake(
            "the guide does not name the last screen of the navigation",
            "test_k05_m7_docs.py::test_the_console_screens_and_operations_in_the_guide_are_the_ones_in_the_code",
            lambda: k05.screen_name_problems(_drop(guide, _last_label("en")), k05.console_screens()),
        ),
        Mistake(
            "the guide states one navigation entry too few",
            "test_k07_m9_docs.py::test_the_getting_started_facts_in_the_documents_are_the_nav_and_the_routes",
            lambda: k07.nav_count_problems(_sub(guide, f"ナビは {n} 項目", f"ナビは {n - 1} 項目"), n),
        ),
        Mistake(
            "the guide no longer states the number of navigation entries",
            "test_k07_m9_docs.py::test_the_getting_started_facts_in_the_documents_are_the_nav_and_the_routes",
            lambda: k07.nav_count_problems(_sub(guide, f"ナビは {n} 項目", "ナビの項目"), n),
        ),
        Mistake(
            "the advanced guide states 13 screens (the number before M12)",
            "test_k14_m12_docs.py::test_the_documents_state_the_number_of_navigation_entries",
            lambda: k14.count_sentence_problems(
                guide, _sub(advanced, f"の {n} 画面です", "の 13 画面です"), k14.FACTS
            ),
        ),
        Mistake(
            "the Japanese catalog renames the last navigation item",
            "test_k12_console_screenshots.py::test_the_navigation_labels_the_tour_names_exist_in_the_japanese_catalog",
            lambda: k12.catalog_problems(renamed, k12.ja_nav_labels()),
        ),
        Mistake(
            "the tour no longer names 「検索」",
            "test_k12_console_screenshots.py::test_the_navigation_labels_the_tour_names_exist_in_the_japanese_catalog",
            lambda: k12.nav_problems(_drop(k12.tour_section(guide), "「検索」"), shell_ja),
        ),
        Mistake(
            "a Japanese glossary entry is reworded",
            "test_y27_glossary_en.py::test_the_japanese_entries_are_the_pinned_ones (per-file SHA-256)",
            lambda: y27.snapshot_problems(y27.snapshot_of(reworded), y27.JAPANESE_SNAPSHOT),
        ),
        Mistake(
            "a Japanese glossary entry is removed",
            "test_y27_glossary_en.py::test_the_japanese_entries_are_the_pinned_ones (per-file SHA-256)",
            lambda: y27.snapshot_problems(y27.snapshot_of(removed), y27.JAPANESE_SNAPSHOT),
        ),
        Mistake(
            "an English glossary file lacks an entry of the Japanese one (language parity)",
            "test_y27_glossary_en.py::test_each_english_file_has_exactly_the_keys_of_its_japanese_file",
            lambda: y27.parity_problems(
                ja["screens.json"], {k: v for k, v in en["screens.json"].items() if k != key}
            ),
        ),
        Mistake(
            "the guide copies a verification count that is not the evidence's",
            "test_k07_m9_docs.py::test_the_numbers_in_the_documents_equal_the_evidence",
            lambda: evidence_copy_problems(_sub(guide, y20_row, wrong_count), "console.md", records, states)[
                0
            ],
        ),
        Mistake(
            "the guide copies a verification count that is not the evidence's (K07's check)",
            "test_k07_m9_docs.py::test_the_numbers_in_the_documents_equal_the_evidence",
            lambda: k07.count_problems(_sub(guide, y20_row, wrong_count), "console.md", records)[0],
        ),
        Mistake(
            "the guide copies a verification count for a task that was never verified",
            "(new in I09: the copy was skipped before; an over-claim of a verification)",
            lambda: evidence_copy_problems(
                guide + f"\n{no_evidence} の verify（S1 99/99）\n", "console.md", records, states
            )[0],
        ),
        Mistake(
            "the guide copies a verification count for an id that is no task",
            "(new in I09: the copy was skipped before)",
            lambda: evidence_copy_problems(
                guide + f"\n| {not_a_task} | done | S1 1/1 |\n", "console.md", records, states
            )[0],
        ),
        Mistake(
            "an overview document claims the status of a task",
            "test_k09_overview_docs.py (status_claim_problems)",
            lambda: k09.status_claim_problems(
                text(ROOT / "MLOPS_FACTORY.md") + "\nI09 は完了した。\n", "m", known
            ),
        ),
        Mistake(
            "the guide links to a document that does not exist",
            "test_k07_m9_docs.py (link_problems)",
            lambda: k07.link_problems(guide + "\n[x](nowhere-i09.md)\n", GUIDE.parent),
        ),
        Mistake(
            "the guide names a file that does not exist",
            "test_k09_overview_docs.py (path_problems)",
            lambda: k09.path_problems(guide + "\n`src/mlops_factory/nowhere_i09.py`\n", "console.md"),
        ),
        Mistake(
            "the guide names a command that does not exist",
            "test_k05_m7_docs.py (command_problems)",
            lambda: k05.command_problems(guide + "\n`factory nowhere-i09`\n", "console.md", tree, targets),
        ),
    ]


def test_i09_s2_every_mistake_example_is_still_rejected() -> None:
    mistakes = _mistakes()
    assert len(mistakes) >= 10
    missed = [m.name for m in mistakes if not m.reject()]
    assert missed == [], missed
    assert len({m.name for m in mistakes}) == len(mistakes), "each mistake is checked on its own"


@pytest.mark.parametrize(
    "name",
    [
        "the guide does not name the last screen of the navigation",
        "the guide states one navigation entry too few",
        "a Japanese glossary entry is reworded",
        "the guide copies a verification count that is not the evidence's",
    ],
)
def test_i09_s2_the_real_documents_pass_the_same_checks(name: str) -> None:
    """The checks that reject the mistakes accept the real documents (they do not reject everything)."""
    k05 = _load_sibling("test_k05_m7_docs")
    k07 = _load_sibling("test_k07_m9_docs")
    y27 = _load_sibling("test_y27_glossary_en")
    guide = text(GUIDE)
    real = {
        "the guide does not name the last screen of the navigation": lambda: k05.screen_name_problems(
            guide, k05.console_screens()
        ),
        "the guide states one navigation entry too few": lambda: k07.nav_count_problems(
            guide, len(declaration().screens)
        ),
        "a Japanese glossary entry is reworded": lambda: y27.snapshot_problems(
            y27.snapshot_of(y27.japanese_raw()), y27.JAPANESE_SNAPSHOT
        ),
        "the guide copies a verification count that is not the evidence's": lambda: evidence_copy_problems(
            guide, "console.md", evidence(), task_states()
        )[0],
    }
    assert name in {m.name for m in _mistakes()}
    assert real[name]() == []
